import _thread
import gc
import inspect
import logging
import os
import pickle
import sys
import time
import traceback

from cpython.exc cimport PyErr_CheckSignals
from cpython.pystate cimport (
    PyGILState_Ensure,
    PyGILState_Release,
    PyGILState_STATE,
)
from libc.stdint cimport int64_t, uint8_t
from libcpp cimport bool as c_bool
from libcpp.functional cimport function
from libcpp.memory cimport dynamic_pointer_cast, make_shared, shared_ptr
from libcpp.pair cimport pair as c_pair
from libcpp.string cimport string as c_string
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector as c_vector

from ray.includes.common cimport (
    CAddress,
    CBuffer,
    CConcurrencyGroup,
    CObjectReference,
    CRayFunction,
    CRayObject,
    CRayStatus,
    CTaskType,
    CWorkerType,
    LocalMemoryBuffer,
    TASK_TYPE_ACTOR_TASK,
    WORKER_TYPE_RESTORE_WORKER,
    WORKER_TYPE_SPILL_WORKER,
)
from ray.includes.libcoreworker cimport CCoreWorkerProcess
from ray.includes.optional cimport optional
from ray.includes.ray_config cimport RayConfig
from ray.includes.unique_ids cimport CObjectID, CTaskID

import ray
from ray._private import external_storage
from ray._private.client_mode_hook import disable_client_hook
import ray._private.ray_constants as ray_constants
import ray.cloudpickle as ray_pickle
from ray.exceptions import RayActorError


logger = logging.getLogger(__name__)


cdef void free_actor_object_callback(const CObjectID &c_object_id) noexcept nogil:
    # Expected to be called on the owner process. Will free on the primary copy holder.
    with gil:
        try:
            object_id = c_object_id.Hex().decode()
            rdt_manager = ray._private.worker.global_worker.rdt_manager
            rdt_manager.queue_or_free_object_primary_copy(object_id)
        except BaseException:
            # Invoked from C++ through a C function pointer, so an exception
            # must not propagate across this boundary. In particular, Cython's
            # traceback handling for an escaping nogil callback can crash the
            # process instead of surfacing the original Python exception.
            logger.exception(
                "Exception in free_actor_object_callback for object %s.",
                c_object_id.Hex().decode("ascii"),
            )

cdef void set_direct_transport_metadata(
        const CObjectID &c_object_id,
        const c_string &c_direct_transport_metadata) noexcept nogil:
    with gil:
        try:
            object_id = c_object_id.Hex().decode()
            tensor_transport_meta = ray_pickle.loads(c_direct_transport_metadata)
            rdt_manager = ray._private.worker.global_worker.rdt_manager
            rdt_manager.set_tensor_transport_metadata_and_trigger_queued_operations(
                object_id, tensor_transport_meta)
        except BaseException:
            # Keep Python exceptions from escaping through the C++ callback.
            # See free_actor_object_callback for why the boundary is noexcept.
            logger.exception(
                "Exception in set_direct_transport_metadata for object %s.",
                c_object_id.Hex().decode("ascii"),
            )

cdef shared_ptr[LocalMemoryBuffer] ray_error_to_memory_buf(ray_error):
    cdef bytes py_bytes = ray_error.to_bytes()
    return make_shared[LocalMemoryBuffer](
        <uint8_t*>py_bytes, len(py_bytes), True)

cdef void pygilstate_release(PyGILState_STATE gstate) nogil:
    with gil:
        PyGILState_Release(gstate)

cdef function[void()] initialize_pygilstate_for_thread() nogil:
    """
    This function initializes a C++ thread to make it be considered as a
    Python thread from the Python interpreter's perspective, regardless of whether
    it is executing Python code or not. This function must be called in a thread
    before executing any Ray tasks on that thread.

    Returns:
        A function that calls `PyGILState_Release` to release the GIL state.
        This function should be called in a thread before the thread exits.

    Reference: https://docs.python.org/3/c-api/init.html#non-python-created-threads
    """
    cdef function[void()] callback
    with gil:
        gstate = PyGILState_Ensure()
        callback = bind(pygilstate_release, ref(gstate))
    return callback

cdef CRayStatus task_execution_handler(
        const CAddress &caller_address,
        CTaskType task_type,
        const c_string task_name,
        const CRayFunction &ray_function,
        const unordered_map[c_string, double] &c_resources,
        const c_vector[shared_ptr[CRayObject]] &c_args,
        const c_vector[CObjectReference] &c_arg_refs,
        const c_string debugger_breakpoint,
        const c_string serialized_retry_exception_allowlist,
        c_vector[c_pair[CObjectID, shared_ptr[CRayObject]]] *returns,
        c_vector[c_pair[CObjectID, shared_ptr[CRayObject]]] *dynamic_returns,
        c_vector[c_pair[CObjectID, c_bool]] *streaming_generator_returns,
        shared_ptr[LocalMemoryBuffer] &creation_task_exception_pb_bytes,
        c_bool *is_retryable_error,
        c_string *actor_repr_name,
        c_string *application_error,
        const c_vector[CConcurrencyGroup] &defined_concurrency_groups,
        const c_string name_of_concurrency_group_to_execute,
        c_bool is_reattempt,
        c_bool is_streaming_generator,
        c_bool should_retry_exceptions,
        int64_t generator_backpressure_num_objects,
        int64_t num_objects_per_yield,
        optional[c_string] c_tensor_transport) nogil:
    with gil, disable_client_hook():
        # Async actor tasks run on a boost fiber stack; re-anchor CPython's
        # stack protection to it. The handler entry is close to the top of the
        # fiber stack, so a small used-stack upper bound suffices. Actor
        # creation tasks are excluded: they run on the regular task-execution
        # pthread, not a fiber, even for async actors.
        if (<int>task_type == <int>TASK_TYPE_ACTOR_TASK
                and CCoreWorkerProcess.GetCoreWorker().GetWorkerContext()
                .CurrentActorIsAsync()):
            RayReanchorStackProtectionToCurrentFiberStack(32 * 1024)

        # Initialize job_config if it hasn't already.
        # Setup system paths configured in job_config.
        maybe_initialize_job_config()

        try:
            try:
                # Exceptions, including task cancellation, should be handled
                # internal to this call. If it does raise an exception, that
                # indicates that there was an internal error.
                execute_task_with_cancellation_handler(
                        caller_address,
                        task_type, task_name,
                        ray_function, c_resources,
                        c_args, c_arg_refs,
                        debugger_breakpoint,
                        serialized_retry_exception_allowlist,
                        returns,
                        dynamic_returns,
                        streaming_generator_returns,
                        is_retryable_error,
                        actor_repr_name,
                        application_error,
                        defined_concurrency_groups,
                        name_of_concurrency_group_to_execute,
                        is_reattempt,
                        is_streaming_generator,
                        should_retry_exceptions,
                        generator_backpressure_num_objects,
                        num_objects_per_yield,
                        c_tensor_transport)
            except Exception as e:
                sys_exit = SystemExit()
                if isinstance(e, RayActorError) and \
                   e.actor_init_failed:
                    traceback_str = str(e)
                    logger.error("Exception raised "
                                 f"in creation task: {traceback_str}")
                    creation_task_exception_pb_bytes = ray_error_to_memory_buf(e)
                    sys_exit.is_creation_task_error = True
                    sys_exit.init_error_message = (
                        "Exception raised from an actor init method. "
                        f"Traceback: {str(e)}")
                else:
                    traceback_str = traceback.format_exc() + (
                        "An unexpected internal error "
                        "occurred while the worker "
                        "was executing a task.")
                    ray._private.utils.push_error_to_driver(
                        ray._private.worker.global_worker,
                        "worker_crash",
                        traceback_str,
                        job_id=None)
                    sys_exit.unexpected_error_traceback = traceback_str
                raise sys_exit
        except SystemExit as e:
            # Tell the core worker to exit as soon as the result objects
            # are processed.
            if hasattr(e, "is_creation_task_error"):
                return CRayStatus.CreationTaskError(e.init_error_message)
            elif e.code is not None and e.code == 0:
                # This means the system exit was
                # normal based on the python convention.
                # https://docs.python.org/3/library/sys.html#sys.exit
                msg = f"Worker exits with an exit code {e.code}."
                if hasattr(e, "ray_terminate_msg"):
                    msg += (f" {e.ray_terminate_msg}")
                return CRayStatus.IntentionalSystemExit(msg)
            else:
                msg = f"Worker exits with an exit code {e.code}."
                # In K8s, SIGTERM likely means we hit memory limits, so print
                # a more informative message there.
                if "KUBERNETES_SERVICE_HOST" in os.environ:
                    msg += (
                        " The worker may have exceeded K8s pod memory limits.")
                if hasattr(e, "ray_terminate_msg"):
                    msg += (f" {e.ray_terminate_msg}")
                if hasattr(e, "unexpected_error_traceback"):
                    msg += (f" {e.unexpected_error_traceback}")
                return CRayStatus.UnexpectedSystemExit(msg)
        except Exception as e:
            msg = "Unexpected exception raised in task execution handler: {}".format(e)
            logger.error(msg)
            return CRayStatus.UnexpectedSystemExit(msg)
        except BaseException as e:
            # Safety net: any BaseException that is not Exception or SystemExit
            # (e.g. KeyboardInterrupt, GeneratorExit) would otherwise escape this
            # cdef function. Without this, Cython silently returns
            # CRayStatus.OK() for unhandled non-Exception/non-SystemExit
            # exceptions, causing a CHECK failure in HandleTaskExecutionResult
            # when return objects are not populated.
            # Convert to UnexpectedSystemExit so the C++ side
            # treats this as a clean worker-exiting task failure.
            #
            # The motivating case is a rapid double `ray.cancel()`. The first
            # cancel raises a KeyboardInterrupt that is caught by
            # `execute_task_with_cancellation_handler`'s
            # `except KeyboardInterrupt` clause, which calls
            # `store_task_errors`. If a second cancel arrives while
            # `store_task_errors` is running, it queues another SIGINT that
            # fires inside the error-storage path. That KeyboardInterrupt
            # cannot be re-caught (we are already inside `except
            # KeyboardInterrupt`), so it escapes all the way out to this
            # handler.
            msg = (
                "BaseException escaped task execution handlers: "
                f"{type(e).__name__}: {e}"
            )
            logger.error(msg)
            return CRayStatus.UnexpectedSystemExit(msg)

    return CRayStatus.OK()

cdef c_bool kill_main_task(const CTaskID &task_id) nogil:
    with gil:
        task_id_to_kill = TaskID(task_id.Binary())
        with current_task_id_lock:
            if current_task_id != task_id_to_kill:
                return False
            _thread.interrupt_main()
            return True


cdef CRayStatus check_signals() nogil:
    cdef optional[c_bool] should_interrupt
    with gil:
        # The Python exceptions are not handled if it is raised from cdef,
        # so we have to handle it here.
        try:
            if sys.is_finalizing():
                return CRayStatus.IntentionalSystemExit(
                    "Python is exiting.".encode("utf-8")
                )
            PyErr_CheckSignals()
        except KeyboardInterrupt:
            return CRayStatus.Interrupted(b"")
        except SystemExit as e:
            error_msg = (
                "SystemExit is raised (sys.exit is called).")
            if e.code is not None:
                error_msg += f" Exit code: {e.code}."
            else:
                error_msg += " Exit code was not specified."

            if hasattr(e, "ray_terminate_msg"):
                error_msg += f" {e.ray_terminate_msg}"

            if e.code is not None and e.code == 0:
                return CRayStatus.IntentionalSystemExit(error_msg.encode("utf-8"))
            else:
                return CRayStatus.UnexpectedSystemExit(error_msg.encode("utf-8"))
        # By default, if signals raise an exception, Python just prints them.
        # To keep the same behavior, we don't handle any other exceptions.

        # ray.cancel marks running sync actor tasks canceled without sending an OS
        # signal to worker threads (CancelActorTaskOnExecutor for non-async actors).
        # Unblock nogil backpressure waits. Uses job/task guards so periodic io threads
        # do not call GetCurrentTaskID() without a job (WorkerContext CHECK).
        #
        # Empty means the core worker is gone, which background threads polling here run
        # into while ray.shutdown() clears it. Report that the same way the
        # sys.is_finalizing() branch above does and let the caller stop; reaching the core
        # worker through GetCoreWorker() instead would exit the process outright.
        should_interrupt = CCoreWorkerProcess.ShouldInterruptTaskForCancellation()
        if not should_interrupt.has_value():
            return CRayStatus.IntentionalSystemExit(b"The core worker is shut down.")
        if should_interrupt.value():
            return CRayStatus.Interrupted(b"")

    return CRayStatus.OK()


cdef void gc_collect() nogil:
     with gil:
        try:
            if RayConfig.instance().start_python_gc_manager_thread():
                start = time.perf_counter()
                worker = ray._private.worker.global_worker
                worker.core_worker.trigger_gc()
                end = time.perf_counter()
                logger.debug("GC event triggered in {} seconds".format(end - start))
            else:
                start = time.perf_counter()
                num_freed = gc.collect()
                end = time.perf_counter()
                if num_freed > 0:
                    logger.debug(
                        "gc.collect() freed {} refs in {} seconds".format(
                            num_freed, end - start))
        except Exception:
            logger.exception("System error during gc_collect")


cdef c_vector[c_string] spill_objects_handler(
        const c_vector[CObjectReference]& object_refs_to_spill) nogil:
    cdef:
        c_vector[c_string] return_urls
        c_vector[c_string] owner_addresses

    with gil:
        object_refs = VectorToObjectRefs(
                object_refs_to_spill,
                skip_adding_local_ref=False)
        for i in range(object_refs_to_spill.size()):
            owner_addresses.push_back(
                    object_refs_to_spill[i].owner_address()
                    .SerializeAsString())
        try:
            with ray._private.worker._changeproctitle(
                    ray_constants.WORKER_PROCESS_TYPE_SPILL_WORKER,
                    ray_constants.WORKER_PROCESS_TYPE_SPILL_WORKER_IDLE):
                urls = external_storage.spill_objects(
                    object_refs, owner_addresses)
            for url in urls:
                return_urls.push_back(url)
        except Exception as err:
            exception_str = (
                "An unexpected internal error occurred while the IO worker "
                "was spilling objects: {}".format(err))
            logger.exception(exception_str)
            ray._private.utils.push_error_to_driver(
                ray._private.worker.global_worker,
                "spill_objects_error",
                traceback.format_exc() + exception_str,
                job_id=None)
        return return_urls


cdef int64_t restore_spilled_objects_handler(
        const c_vector[CObjectReference]& object_refs_to_restore,
        const c_vector[c_string]& object_urls) nogil:
    cdef:
        int64_t bytes_restored = 0
    with gil:
        urls = []
        size = object_urls.size()
        for i in range(size):
            urls.append(object_urls[i])
        object_refs = VectorToObjectRefs(
                object_refs_to_restore,
                skip_adding_local_ref=False)
        try:
            with ray._private.worker._changeproctitle(
                    ray_constants.WORKER_PROCESS_TYPE_RESTORE_WORKER,
                    ray_constants.WORKER_PROCESS_TYPE_RESTORE_WORKER_IDLE):
                bytes_restored = external_storage.restore_spilled_objects(
                    object_refs, urls)
        except Exception:
            exception_str = (
                "An unexpected internal error occurred while the IO worker "
                "was restoring spilled objects.")
            logger.exception(exception_str)
            if os.getenv("RAY_BACKEND_LOG_LEVEL") == "debug":
                ray._private.utils.push_error_to_driver(
                    ray._private.worker.global_worker,
                    "restore_objects_error",
                    traceback.format_exc() + exception_str,
                    job_id=None)
    return bytes_restored


cdef void delete_spilled_objects_handler(
        const c_vector[c_string]& object_urls,
        CWorkerType worker_type) nogil:
    with gil:
        urls = []
        size = object_urls.size()
        for i in range(size):
            urls.append(object_urls[i])
        try:
            # Get proctitle.
            if <int> worker_type == <int> WORKER_TYPE_SPILL_WORKER:
                original_proctitle = (
                    ray_constants.WORKER_PROCESS_TYPE_SPILL_WORKER_IDLE)
                proctitle = (
                    ray_constants.WORKER_PROCESS_TYPE_SPILL_WORKER_DELETE)
            elif <int> worker_type == <int> WORKER_TYPE_RESTORE_WORKER:
                original_proctitle = (
                    ray_constants.WORKER_PROCESS_TYPE_RESTORE_WORKER_IDLE)
                proctitle = (
                    ray_constants.WORKER_PROCESS_TYPE_RESTORE_WORKER_DELETE)
            else:
                assert False, ("This line shouldn't be reachable.")

            # Delete objects.
            with ray._private.worker._changeproctitle(
                    proctitle,
                    original_proctitle):
                external_storage.delete_spilled_objects(urls)
        except Exception:
            exception_str = (
                "An unexpected internal error occurred while the IO worker "
                "was deleting spilled objects.")
            logger.exception(exception_str)
            ray._private.utils.push_error_to_driver(
                ray._private.worker.global_worker,
                "delete_spilled_objects_error",
                traceback.format_exc() + exception_str,
                job_id=None)


cdef c_bool cancel_async_actor_task(const CTaskID &c_task_id) nogil:
    """Attempt to cancel a task running in this asyncio actor.

    Returns True if the task was currently running and was cancelled, else False.

    Note that the underlying asyncio task may not actually have been cancelled: it
    could already have completed or else might not gracefully handle cancellation.
    The return value only indicates that the task was found and cancelled.
    """
    with gil:
        try:
            task_id = TaskID(c_task_id.Binary())
            worker = ray._private.worker.global_worker
            fut = worker.core_worker.get_future_for_running_task(task_id)
            if fut is None:
                # Either the task hasn't started executing yet or already finished.
                return False

            fut.cancel()
            return True
        except Exception:
            logger.exception("System error during cancel_async_actor_task")
            return False


cdef void unhandled_exception_handler(const CRayObject& error) nogil:
    with gil:
        worker = ray._private.worker.global_worker
        data = None
        metadata = None
        if error.HasData():
            data = Buffer.make(error.GetData())
        if error.HasMetadata():
            metadata = Buffer.make(error.GetMetadata()).to_pybytes()
        # TODO(ekl) why does passing a ObjectRef.nil() lead to shutdown errors?
        object_ids = [None]
        worker.raise_errors([SerializedRayObject(data, metadata, None)], object_ids)


def maybe_initialize_job_config():
    try:
        with job_config_initialization_lock:
            global job_config_initialized
            if job_config_initialized:
                return
            # Add code search path to sys.path, set load_code_from_local.
            core_worker = ray._private.worker.global_worker.core_worker
            code_search_path = core_worker.get_job_config().code_search_path
            load_code_from_local = False
            if code_search_path:
                load_code_from_local = True
                for p in code_search_path:
                    if os.path.isfile(p):
                        p = os.path.dirname(p)
                    sys.path.insert(0, p)
            ray._private.worker.global_worker.set_load_code_from_local(load_code_from_local)

            # Add driver's system path to sys.path
            py_driver_sys_path = core_worker.get_job_config().py_driver_sys_path
            if py_driver_sys_path:
                for p in py_driver_sys_path:
                    sys.path.insert(0, p)

            # Cache and set the current job id.
            job_id = core_worker.get_current_job_id()
            ray._private.worker.global_worker.set_cached_job_id(job_id)

            # Record the task name via :task_name: magic token in the log file.
            # This is used for the prefix in driver logs `(task_name pid=123) ...`
            job_id_magic_token = "{}{}\n".format(
                ray_constants.LOG_PREFIX_JOB_ID, job_id.hex())
            # Print on both .out and .err
            print(job_id_magic_token, end="")
            print(job_id_magic_token, file=sys.stderr, end="")

            # Configure worker process's Python logging.
            serialized_py_logging_config = \
                core_worker.get_job_config().serialized_py_logging_config
            if serialized_py_logging_config:
                logging_config = pickle.loads(serialized_py_logging_config)
                try:
                    logging_config._apply()
                except Exception as e:
                    backtrace = \
                        "".join(traceback.format_exception(type(e), e, e.__traceback__))
                    core_worker.drain_and_exit_worker("user", backtrace)
            job_config_initialized = True
    except Exception:
        logger.exception("System error during maybe_initialize_job_config")


# This function introduces ~2-7us of overhead per call (i.e., it can be called
# up to hundreds of thousands of times per second).
cdef void get_py_stack(c_string* stack_out) nogil:
    """Get the Python call site.

    This can be called from within C++ code to retrieve the file name and line
    number of the Python code that is calling into the core worker.
    """
    with gil:
        try:
            frame = inspect.currentframe()
        except ValueError:  # overhead of exception handling is about 20us
            stack_out[0] = "".encode("ascii")
            return
        msg_frames = []
        while frame and len(msg_frames) < 4:
            filename = frame.f_code.co_filename
            # Decode Ray internal frames to add annotations.
            if filename.endswith("_private/worker.py"):
                if frame.f_code.co_name == "put":
                    msg_frames = ["(put object) "]
            elif filename.endswith("_private/workers/default_worker.py"):
                pass
            elif filename.endswith("ray/remote_function.py"):
                # TODO(ekl) distinguish between task return objects and
                # arguments. This can only be done in the core worker.
                msg_frames = ["(task call) "]
            elif filename.endswith("ray/actor.py"):
                # TODO(ekl) distinguish between actor return objects and
                # arguments. This can only be done in the core worker.
                msg_frames = ["(actor call) "]
            elif filename.endswith("_private/serialization.py"):
                if frame.f_code.co_name == "id_deserializer":
                    msg_frames = ["(deserialize task arg) "]
            else:
                msg_frames.append("{}:{}:{}".format(
                    frame.f_code.co_filename, frame.f_code.co_name,
                    frame.f_lineno))
            frame = frame.f_back
        stack_out[0] = (ray_constants.CALL_STACK_LINE_DELIMITER
                        .join(msg_frames).encode("ascii"))

cdef shared_ptr[CBuffer] string_to_buffer(c_string& c_str):
    cdef shared_ptr[CBuffer] empty_metadata
    if c_str.size() == 0:
        return empty_metadata
    return dynamic_pointer_cast[
        CBuffer, LocalMemoryBuffer](
            make_shared[LocalMemoryBuffer](
                <uint8_t*>(c_str.data()), c_str.size(), True))


cdef void call_actor_shutdown() noexcept nogil:
    """C++ wrapper function that calls the Python actor shutdown callback."""
    with gil:
        core_worker = ray._private.worker.global_worker.core_worker
        if core_worker.current_actor_is_asyncio():
            core_worker.stop_and_join_asyncio_threads_if_exist()

        _call_actor_shutdown()


def _call_actor_shutdown():
    """Internal function that calls actor's __ray_shutdown__ method."""
    try:
        worker = ray._private.worker.global_worker

        if not worker.actors:
            return

        actor_id, actor_instance = next(iter(worker.actors.items()))
        if actor_instance is not None:
            # Only call __ray_shutdown__ if the method exists and is callable
            # This preserves backward compatibility: actors without __ray_shutdown__
            # use Python's normal exit flow (including atexit handlers)
            if hasattr(actor_instance, '__ray_shutdown__') and callable(getattr(actor_instance, '__ray_shutdown__')):
                try:
                    actor_instance.__ray_shutdown__()
                except Exception:
                    logger.exception("Error during actor __ray_shutdown__ method")
            # Always clean up the actor instance
            worker.actors.pop(actor_id, None)
    except Exception:
        # Catch any system-level exceptions to prevent propagation to C++
        logger.exception("System error during actor shutdown callback")
