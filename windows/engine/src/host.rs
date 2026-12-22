use std::ffi::c_void;

type This = *mut c_void;

macro_rules! forward {
    ($($name:ident($($arg:ident: $kind:ty),*) -> $result:ty;)*) => {
        $(
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $name(
                method: unsafe extern "system" fn(This $(, $kind)*) -> $result,
                this: This
                $(, $arg: $kind)*
            ) -> $result {
                unsafe { method(this $(, $arg)*) }
            }
        )*
    };
}

forward! {
    hushward_call_unknown() -> u32;
    hushward_call_stream(buffer: *mut c_void, bytes: i32, done: *mut i32) -> i32;
    hushward_call_edit(id: u32) -> i32;
    hushward_call_perform(id: u32, value: f64) -> i32;
    hushward_call_restart(flags: i32) -> i32;
    hushward_call_count() -> i32;
    hushward_call_item(index: i32) -> *mut c_void;
    hushward_call_point(index: i32, offset: *mut i32, value: *mut f64) -> i32;
}
