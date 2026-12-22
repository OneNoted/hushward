unsigned hushward_call_unknown(unsigned (*method)(void *), void *object) { return method(object); }

int hushward_call_stream(int (*method)(void *, void *, int, int *), void *object, void *buffer, int bytes, int *done) {
    return method(object, buffer, bytes, done);
}

int hushward_call_edit(int (*method)(void *, unsigned), void *object, unsigned id) { return method(object, id); }

int hushward_call_perform(int (*method)(void *, unsigned, double), void *object, unsigned id, double value) {
    return method(object, id, value);
}

int hushward_call_restart(int (*method)(void *, int), void *object, int flags) { return method(object, flags); }

int hushward_call_count(int (*method)(void *), void *object) { return method(object); }

void *hushward_call_item(void *(*method)(void *, int), void *object, int index) { return method(object, index); }

int hushward_call_point(int (*method)(void *, int, int *, double *), void *object, int index, int *offset, double *value) {
    return method(object, index, offset, value);
}

unsigned hushward_count(unsigned *counter, int by) { return __atomic_add_fetch(counter, (unsigned)by, __ATOMIC_ACQ_REL); }
