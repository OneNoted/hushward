use anyhow::{Context as _, Result, bail, ensure};
use libloading::Library;
use std::{
    ffi::{CStr, CString, c_char, c_int, c_uint, c_void},
    marker::PhantomData,
    ptr::null_mut,
    sync::Arc,
};

type Handle = *mut c_void;
type Status = c_int;

#[cfg(windows)]
const LIBRARY: &str = "nvcuda.dll";
#[cfg(not(windows))]
const LIBRARY: &str = "libcuda.so.1";

const SCHED_BLOCKING_SYNC: c_uint = 4;
const JIT_ERROR_LOG_BUFFER: c_int = 5;
const JIT_ERROR_LOG_BUFFER_SIZE: c_int = 6;

#[cfg(windows)]
fn open_library() -> Result<Library, libloading::Error> {
    use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library as System};
    unsafe { System::load_with_flags(LIBRARY, LOAD_LIBRARY_SEARCH_SYSTEM32) }.map(Into::into)
}

#[cfg(not(windows))]
fn open_library() -> Result<Library, libloading::Error> {
    unsafe { Library::new(LIBRARY) }
}

macro_rules! driver {
    ($($field:ident = $symbol:literal ( $($arg:ty),* );)*) => {
        struct Driver {
            $($field: unsafe extern "system" fn($($arg),*) -> Status,)*
            error_name: unsafe extern "system" fn(Status, *mut *const c_char) -> Status,
            _library: Library,
        }
        impl Driver {
            fn load() -> Result<Self> {
                let library = open_library().with_context(|| {
                    format!("{LIBRARY} not found. Install or update the NVIDIA graphics driver")
                })?;
                unsafe {
                    Ok(Self {
                        $($field: *library.get(concat!($symbol, "\0").as_bytes()).context($symbol)?,)*
                        error_name: *library.get(b"cuGetErrorName\0")?,
                        _library: library,
                    })
                }
            }
        }
    };
}

driver! {
    init = "cuInit"(c_uint);
    device_count = "cuDeviceGetCount"(*mut c_int);
    device_get = "cuDeviceGet"(*mut c_int, c_int);
    device_name = "cuDeviceGetName"(*mut c_char, c_int, c_int);
    context_flags = "cuDevicePrimaryCtxSetFlags_v2"(c_int, c_uint);
    context_retain = "cuDevicePrimaryCtxRetain"(*mut Handle, c_int);
    context_release = "cuDevicePrimaryCtxRelease_v2"(c_int);
    context_current = "cuCtxSetCurrent"(Handle);
    module_load = "cuModuleLoadDataEx"(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_unload = "cuModuleUnload"(Handle);
    module_function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    alloc = "cuMemAlloc_v2"(*mut u64, usize);
    free = "cuMemFree_v2"(u64);
    upload = "cuMemcpyHtoDAsync_v2"(u64, *const c_void, usize, Handle);
    download = "cuMemcpyDtoHAsync_v2"(*mut c_void, u64, usize, Handle);
    fill = "cuMemsetD8Async"(u64, u8, usize, Handle);
    host_alloc = "cuMemAllocHost_v2"(*mut *mut c_void, usize);
    host_free = "cuMemFreeHost"(*mut c_void);
    stream_create = "cuStreamCreateWithPriority"(*mut Handle, c_uint, c_int);
    stream_destroy = "cuStreamDestroy_v2"(Handle);
    stream_sync = "cuStreamSynchronize"(Handle);
    launch = "cuLaunchKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void);
}

impl Driver {
    fn check(&self, status: Status, what: &str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        let known = unsafe { (self.error_name)(status, &mut name) } == 0 && !name.is_null();
        let name = if known {
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("CUDA error {status}")
        };
        bail!("{what}: {name}")
    }
}

pub fn devices() -> Result<Vec<String>> {
    let driver = Driver::load()?;
    list(&driver)
}

fn list(driver: &Driver) -> Result<Vec<String>> {
    driver.check(unsafe { (driver.init)(0) }, "Start CUDA")?;
    let mut count = 0;
    driver.check(unsafe { (driver.device_count)(&mut count) }, "Count GPUs")?;
    (0..count)
        .map(|index| {
            let mut device = 0;
            driver.check(
                unsafe { (driver.device_get)(&mut device, index) },
                "Open GPU",
            )?;
            let mut name = [0 as c_char; 128];
            driver.check(
                unsafe { (driver.device_name)(name.as_mut_ptr(), name.len() as c_int, device) },
                "Read GPU name",
            )?;
            Ok(unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned())
        })
        .collect()
}

pub struct Gpu {
    driver: Driver,
    device: c_int,
    context: Handle,
    stream: Handle,
    pub name: String,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    pub fn open(index: usize) -> Result<Arc<Self>> {
        let driver = Driver::load()?;
        let names = list(&driver)?;
        ensure!(!names.is_empty(), "No NVIDIA GPU found");
        let name = names
            .get(index)
            .with_context(|| format!("GPU {index} does not exist; found {}", names.join(", ")))?
            .clone();
        let mut device = 0;
        driver.check(
            unsafe { (driver.device_get)(&mut device, index as c_int) },
            "Open GPU",
        )?;
        unsafe { (driver.context_flags)(device, SCHED_BLOCKING_SYNC) };
        let mut context = null_mut();
        driver.check(
            unsafe { (driver.context_retain)(&mut context, device) },
            "Create CUDA context",
        )?;
        let mut gpu = Self {
            driver,
            device,
            context,
            stream: null_mut(),
            name,
        };
        gpu.attach()?;
        let mut stream = null_mut();
        gpu.check(
            unsafe { (gpu.driver.stream_create)(&mut stream, 0, -1) },
            "Create CUDA stream",
        )?;
        gpu.stream = stream;
        Ok(Arc::new(gpu))
    }

    fn check(&self, status: Status, what: &str) -> Result<()> {
        self.driver.check(status, what)
    }

    pub fn attach(&self) -> Result<()> {
        self.check(
            unsafe { (self.driver.context_current)(self.context) },
            "Use CUDA context",
        )
    }

    pub fn sync(&self) -> Result<()> {
        self.check(
            unsafe { (self.driver.stream_sync)(self.stream) },
            "Run model on the GPU",
        )
    }

    pub fn zero(&self, at: u64, bytes: usize) -> Result<()> {
        self.check(
            unsafe { (self.driver.fill)(at, 0, bytes, self.stream) },
            "Clear GPU memory",
        )
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            (self.driver.context_current)(self.context);
            if !self.stream.is_null() {
                (self.driver.stream_destroy)(self.stream);
            }
            (self.driver.context_release)(self.device);
        }
    }
}

pub struct Module {
    gpu: Arc<Gpu>,
    handle: Handle,
}

unsafe impl Send for Module {}

impl Module {
    pub fn load(gpu: &Arc<Gpu>, ptx: &str) -> Result<Self> {
        let source = CString::new(ptx)?;
        let mut log = vec![0u8; 8192];
        let mut options = [JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE];
        let mut values = [log.as_mut_ptr().cast::<c_void>(), log.len() as *mut c_void];
        let mut handle = null_mut();
        let status = unsafe {
            (gpu.driver.module_load)(
                &mut handle,
                source.as_ptr().cast(),
                options.len() as c_uint,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        gpu.check(status, "Compile GPU code").with_context(|| {
            let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
            String::from_utf8_lossy(&log[..end]).into_owned()
        })?;
        Ok(Self {
            gpu: gpu.clone(),
            handle,
        })
    }

    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let symbol = CString::new(name)?;
        let mut handle = null_mut();
        self.gpu.check(
            unsafe { (self.gpu.driver.module_function)(&mut handle, self.handle, symbol.as_ptr()) },
            name,
        )?;
        Ok(Kernel(handle))
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        let _ = self.gpu.attach();
        unsafe { (self.gpu.driver.module_unload)(self.handle) };
    }
}

#[derive(Clone, Copy)]
pub struct Kernel(Handle);

unsafe impl Send for Kernel {}

pub trait Arg {
    fn pointer(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }
}

impl Arg for i32 {}
impl Arg for u64 {}

impl Gpu {
    pub fn launch(
        &self,
        kernel: Kernel,
        blocks: (usize, usize),
        threads: usize,
        args: &[&dyn Arg],
    ) -> Result<()> {
        let mut pointers: Vec<_> = args.iter().map(|arg| arg.pointer()).collect();
        let status = unsafe {
            (self.driver.launch)(
                kernel.0,
                blocks.0 as c_uint,
                blocks.1 as c_uint,
                1,
                threads as c_uint,
                1,
                1,
                0,
                self.stream,
                pointers.as_mut_ptr(),
                null_mut(),
            )
        };
        self.check(status, "Launch GPU kernel")
    }
}

pub struct Buffer {
    gpu: Arc<Gpu>,
    pub at: u64,
    bytes: usize,
}

impl Buffer {
    pub fn new(gpu: &Arc<Gpu>, bytes: usize) -> Result<Self> {
        let mut at = 0;
        gpu.check(
            unsafe { (gpu.driver.alloc)(&mut at, bytes.max(16)) },
            "Reserve GPU memory",
        )?;
        Ok(Self {
            gpu: gpu.clone(),
            at,
            bytes,
        })
    }

    pub fn floats(gpu: &Arc<Gpu>, values: &[f32]) -> Result<Self> {
        let buffer = Self::new(gpu, size_of_val(values))?;
        gpu.check(
            unsafe {
                (gpu.driver.upload)(buffer.at, values.as_ptr().cast(), buffer.bytes, gpu.stream)
            },
            "Upload weights",
        )?;
        gpu.sync()?;
        Ok(buffer)
    }

    pub fn zero(&self) -> Result<()> {
        self.gpu.zero(self.at, self.bytes)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let _ = self.gpu.attach();
        unsafe { (self.gpu.driver.free)(self.at) };
    }
}

pub struct Pinned {
    gpu: Arc<Gpu>,
    data: *mut f32,
    len: usize,
    _owned: PhantomData<f32>,
}

unsafe impl Send for Pinned {}

impl Pinned {
    pub fn new(gpu: &Arc<Gpu>, len: usize) -> Result<Self> {
        let mut data = null_mut();
        gpu.check(
            unsafe { (gpu.driver.host_alloc)(&mut data, len * 4) },
            "Reserve transfer memory",
        )?;
        unsafe { data.cast::<f32>().write_bytes(0, len) };
        Ok(Self {
            gpu: gpu.clone(),
            data: data.cast(),
            len,
            _owned: PhantomData,
        })
    }

    pub fn samples_mut(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.data, self.len) }
    }

    pub fn samples(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }

    pub fn upload(&self, target: &Buffer, len: usize) -> Result<()> {
        ensure!(
            len <= self.len && len * 4 <= target.bytes,
            "Upload is too large"
        );
        self.gpu.check(
            unsafe {
                (self.gpu.driver.upload)(target.at, self.data.cast(), len * 4, self.gpu.stream)
            },
            "Upload audio",
        )
    }

    pub fn download(&mut self, source: &Buffer, len: usize) -> Result<()> {
        ensure!(
            len <= self.len && len * 4 <= source.bytes,
            "Download is too large"
        );
        self.gpu.check(
            unsafe {
                (self.gpu.driver.download)(self.data.cast(), source.at, len * 4, self.gpu.stream)
            },
            "Download audio",
        )
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        let _ = self.gpu.attach();
        unsafe { (self.gpu.driver.host_free)(self.data.cast()) };
    }
}
