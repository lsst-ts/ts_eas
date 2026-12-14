# This file is part of ts_eas.
#
# Developed for the Vera C. Rubin Observatory Telescope and Site Systems.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

__all__ = ["command_wrapper", "close_command_tasks", "DEFAULT_DORMANT_TIME"]

# TODO: SSW-3348 Refactor to eliminate the decorator and avoid use of setattr.

import asyncio
import dataclasses
import functools
import logging
from typing import Any, Callable, Coroutine

from lsst.ts import salobj
from lsst.ts.utils import current_tai

ExceptionCallback = Callable[[Exception], None]
MergeFunction = Callable[[list[dict[str, Any]], list[dict[str, Any]]], list[dict[str, Any]]]

DEFAULT_DORMANT_TIME = 60.0
TASK_ATTR_REGISTRY = "_command_wrapper_task_attrs"


@dataclasses.dataclass
class _CommandRequest:
    """The command calls a task is to make.

    Attributes
    ----------
    kwargs_list : `list` [`dict` [`str`, `Any`]]
        Keyword arguments for each command call.
    sent : `bool`
        True once the task has started sending the calls.
    """

    kwargs_list: list[dict[str, Any]]
    sent: bool = False


def _command_label(remote: salobj.Remote, command: salobj.topics.RemoteCommand) -> str:
    """Return a display label for the remote command.

    Parameters
    ----------
    remote : `~salobj.Remote`
        The SAL remote associated with the command.
    command : `~salobj.topics.RemoteCommand`
        The command object used to generate the label.

    Returns
    -------
    `str`
        Human-readable label for logging and diagnostics.
    """
    remote_name = remote.salinfo.name
    index = remote.salinfo.index
    command_name = command.topic_info.attr_name
    if index is not None and index > 0:
        return f"{remote_name}:{index}.{command_name}"
    return f"{remote_name}.{command_name}"


def _get_remote_lock(instance: Any, remote_attr: str) -> asyncio.Lock:
    """Return a per-instance lock for a remote command stream.

    The lock is retrieved from the specified object. It will be created if it
    does not exist. The retrieved lock should be used for gating of access to
    commands on a SALobj Remote.

    Parameters
    ----------
    instance : `Any`
        The object from which to retrieve a lock instance.
    remote_attr : `str`
        The name of the lock attribute.

    Returns
    -------
    lock : `asyncio.Lock`
        An asyncio lock for ensuring commands are sent to the Remote one at a
        time.
    """
    lock_attr = f"_{remote_attr}_command_lock"
    lock = getattr(instance, lock_attr, None)
    if lock is None:
        lock = asyncio.Lock()
        setattr(instance, lock_attr, lock)
    return lock


async def _run_command(
    *,
    log: logging.Logger,
    remote: salobj.Remote,
    command: salobj.topics.RemoteCommand,
    request: _CommandRequest,
    timeout: float | None,
    command_timeout: float,
    dormant_time: float,
    allow_send: Callable[[], bool] | None,
    exception_callback: ExceptionCallback | None,
    send_lock: asyncio.Lock,
) -> None:
    """Wait for ENABLED, issue command calls, and handle errors.

    Parameters
    ----------
    log : `logging.Logger`
        Logger to use for warnings and exceptions.
    remote : `~salobj.Remote`
        Remote whose summary state gates command issuance.
    command : `~salobj.topics.RemoteCommand`
        Command to invoke once the remote is ENABLED.
    request : `_CommandRequest`
        The command calls to make. Marked as sent just before the first call.
    timeout : `float` | `None`
        Maximum time (seconds) to wait for ENABLED, or None to wait
        indefinitely.
    command_timeout : `float`
        Maximum time (seconds) to wait for command acknowledgement.
    dormant_time : `float`
        Sleep interval between summary state checks.
    allow_send : `Callable` | `None`
        Optional predicate that must return True for the command to be
        scheduled or sent. If it returns False, the command is dropped.
    exception_callback : `ExceptionCallback` | `None`
        Optional callback invoked when the command raises an exception.
    """
    label = _command_label(remote, command)
    deadline = None if timeout is None else current_tai() + timeout

    if allow_send is not None and not allow_send():
        log.debug(f"Command {label} not allowed (EAS not enabled?)")
        return

    try:
        async with send_lock:
            while deadline is None or deadline > current_tai():
                summary_state = remote.evt_summaryState.get()
                if summary_state is not None and summary_state.summaryState == salobj.State.ENABLED:
                    request.sent = True
                    for kwargs in request.kwargs_list:
                        await command.set_start(timeout=command_timeout, **kwargs)
                    return
                await asyncio.sleep(dormant_time)

        log.warning(f"Command {label} timed out waiting for CSC to be enabled.")

    except asyncio.CancelledError as e:
        if e.args and e.args[0] == "superseded":
            log.warning(f"Prior call to {label} was superseded.")
        elif e.args and e.args[0] == "merged":
            log.info(f"Unsent call to {label} was merged into the next one.")
        raise
    except Exception as e:
        log.warning(
            f"Error returned by {label}:\n{e}",
            exc_info=True,
        )
        if exception_callback is not None:
            try:
                exception_callback(e)
            except Exception:
                log.exception(f"{label}: exception_callback raised.")


def _normalize_kwargs_list(result: Any) -> list[dict[str, Any]] | None:
    """Normalize a decorator result into a list of kwargs dicts.

    Parameters
    ----------
    result : `Any`
        Value returned by the wrapped method.

    Returns
    -------
    `list` [`dict` [`str`, `Any`]] | `None`
        Normalized list of kwargs mappings, or None to skip execution.

    Raises
    ------
    `TypeError`
        If the decorator returned neither `dict` nor `list` nor `None`.
    """
    if result is None:
        return None
    if isinstance(result, dict):
        return [result]
    if isinstance(result, list):
        return result
    raise TypeError("Command wrapper expected a dict or list of dicts.")


def command_wrapper(
    *,
    remote_attr: str,
    command_attr: str,
    timeout: float | None = None,
    command_timeout: float = salobj.topics.remote_command.DEFAULT_TIMEOUT,
    dormant_time: float = DEFAULT_DORMANT_TIME,
    allow_send_attr: str = "allow_send",
    exception_callback_attr: str = "command_exception_callback",
    merge: MergeFunction | None = None,
) -> Callable[[Callable[..., Coroutine[Any, Any, Any]]], Callable[..., Coroutine[Any, Any, None]]]:
    """Decorate an async method to issue a command when the CSC is ENABLED.

    Parameters
    ----------
    remote_attr : `str`
        Attribute name on the instance that resolves to a `~salobj.Remote`.
    command_attr : `str`
        Attribute name on the remote that resolves to the command topic.
    timeout : `float` | `None`
        Maximum time to wait for ENABLED, or None to wait indefinitely.
    command_timeout : `float`
        Maximum time to wait for command acknowledgement, or omit to use
        the default `set_start` timeout.
    dormant_time : `float`
        Sleep interval between summary state checks.
    allow_send_attr : `str`
        Attribute name on the instance containing a callable that reports
        whether the command should be blocked (because EAS is not ENABLED).
    exception_callback_attr : `str`
        Attribute name on the instance containing an exception callback.
    merge : `MergeFunction` | `None`
        Combines the calls of an earlier, unsent call with those of the new
        one, for a command such as setLouvers that can leave things out. If
        None, the unsent call is dropped.

    Returns
    -------
    `Callable`
        Decorator that wraps async methods with the command behavior.
    """

    def decorator(func: Callable[..., Coroutine[Any, Any, Any]]) -> Callable[..., Coroutine[Any, Any, None]]:
        """Wrap an async method with gating and supersession behavior.

        Parameters
        ----------
        func : `Callable`
            Async method that returns command kwargs.

        Returns
        -------
        `Callable`
            Wrapped async method that schedules the command task.
        """
        task_attr = f"_{func.__name__}_command_task"
        request_attr = f"_{func.__name__}_command_request"

        @functools.wraps(func)
        async def wrapped(self: Any, *args: Any, **kwargs: Any) -> None:
            """Execute the wrapped method and schedule the command task.

            Parameters
            ----------
            self : `Any`
                Instance on which the method is invoked.
            *args : `tuple`
                Positional arguments forwarded to the wrapped method.
            **kwargs : `dict`
                Keyword arguments forwarded to the wrapped method.
            """
            kwargs_list = _normalize_kwargs_list(await func(self, *args, **kwargs))
            if not kwargs_list:
                return

            remote = getattr(self, remote_attr)
            command = getattr(remote, command_attr)
            log = getattr(self, "log", logging.getLogger(__name__))
            allow_send = getattr(self, allow_send_attr, None)
            exception_callback = getattr(self, exception_callback_attr, None)
            send_lock = _get_remote_lock(self, remote_attr)

            old_task = getattr(self, task_attr, None)
            old_request: _CommandRequest | None = getattr(self, request_attr, None)
            # The new call takes the place of an earlier one still running.
            # If that one hasn't sent anything yet, `merge` folds it in.
            reason = "superseded"
            if (
                merge is not None
                and old_task
                and not old_task.done()
                and old_request is not None
                and not old_request.sent
            ):
                kwargs_list = merge(old_request.kwargs_list, kwargs_list)
                reason = "merged"

            request = _CommandRequest(kwargs_list=kwargs_list)
            setattr(self, request_attr, request)
            new_task = asyncio.create_task(
                _run_command(
                    log=log,
                    remote=remote,
                    command=command,
                    request=request,
                    timeout=timeout,
                    command_timeout=command_timeout,
                    dormant_time=dormant_time,
                    allow_send=allow_send,
                    exception_callback=exception_callback,
                    send_lock=send_lock,
                )
            )
            setattr(self, task_attr, new_task)

            # Track task attribute names per instance so they can be cleaned up
            # when superseded or when close_command_tasks is called.
            registry = getattr(self, TASK_ATTR_REGISTRY, None)
            if registry is None:
                registry = []
                setattr(self, TASK_ATTR_REGISTRY, registry)
            if task_attr not in registry:
                registry.append(task_attr)

            if old_task and not old_task.done():
                old_task.cancel(reason)
                try:
                    await old_task
                except asyncio.CancelledError as e:
                    # If the exception contains `reason`, then it was
                    # cancelled by the call above and the exception should
                    # not be propagated. If not, it was cancelled by some
                    # other mechanism and the exception must be propagated
                    # upward.
                    if e.args and e.args[0] == reason:
                        pass
                    else:
                        raise

        setattr(wrapped, "_command_task_attr", task_attr)
        return wrapped

    return decorator


async def close_command_tasks(instance: Any) -> None:
    """Cancel and await any in-flight command tasks created by decorators.

    Parameters
    ----------
    instance : `Any`
        Object that owns command tasks created by `command_wrapper`.
    """
    task_attrs = getattr(instance, TASK_ATTR_REGISTRY, [])
    log = getattr(instance, "log", logging.getLogger(__name__))

    for task_attr in list(task_attrs):
        task = getattr(instance, task_attr, None)
        if not task:
            continue
        setattr(instance, task_attr, None)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("Unexpected exception while sending CSC command.")
