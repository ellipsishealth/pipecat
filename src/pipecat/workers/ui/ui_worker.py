#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""UIWorker: LLM worker that dispatches UI events from the client."""

import asyncio
import json
import time
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from loguru import logger
from pydantic import BaseModel

from pipecat.bus.messages import (
    BusJobRequestMessage,
    BusJobResponseMessage,
    BusJobResponseUrgentMessage,
    BusJobUpdateMessage,
    BusJobUpdateUrgentMessage,
    BusMessage,
)
from pipecat.bus.ui_messages import (
    _UI_CANCEL_TASK_BUS_EVENT_NAME,
    _UI_SNAPSHOT_BUS_EVENT_NAME,
    BusUICommandMessage,
    BusUIEventMessage,
    BusUITaskCompletedMessage,
    BusUITaskUpdateMessage,
)
from pipecat.frames.frames import LLMContextFrame, LLMMessagesAppendFrame, LLMMessagesUpdateFrame
from pipecat.pipeline.job_context import JobGroupError, JobStatus
from pipecat.pipeline.job_decorator import job
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMUserAggregatorParams,
)
from pipecat.processors.frameworks.rtvi.models import (
    Click,
    Highlight,
    ScrollTo,
    SelectText,
    SetInputValue,
)
from pipecat.services.llm_service import LLMService
from pipecat.workers.llm.llm_context_worker import LLMContextWorker
from pipecat.workers.ui.ui_event_decorator import _collect_ui_event_handlers
from pipecat.workers.ui.ui_job_context import UserJobGroupContext
from pipecat.workers.ui.ui_prompts import UI_STATE_PROMPT_GUIDE


@dataclass
class _UserJobGroupRegistration:
    """Metadata kept on a UIWorker for each in-flight user job group.

    The registry is the lookup the worker uses to decide which bus
    job messages to forward to the client and whether a client
    ``__cancel_task`` event should be honored.
    """

    worker_names: list[str]
    label: str | None
    cancellable: bool


class UIWorker(LLMContextWorker):
    """LLM worker that dispatches UI events from the client.

    Receives ``BusUIEventMessage`` (republished by the native UI bridge
    in ``PipelineWorker``) and dispatches each one to the matching
    ``@on_ui_event(name)`` handler. By default every event is also
    appended to the LLM context as
    ``<ui_event name="...">payload</ui_event>`` so the worker can reason
    about what the user just did on the next inference.

    ## Canonical pattern

    A ``UIWorker`` is the delegate side of a voice ↔ UI split: the
    voice layer (the main pipeline's LLM, or a separate ``LLMWorker``)
    receives the user's transcript and delegates UI-relevant work to
    this worker via
    ``job("ui_worker_name", name="respond", payload={"query": text})``.
    The built-in ``respond`` job runs: ``<ui_state>`` is auto-injected,
    the LLM picks a tool, and the job completes with a spoken reply
    the voice worker hands to TTS.

    A working subclass needs two things: an LLM and a ``@tool`` that
    calls ``respond_to_job`` to finish the turn. The built-in
    ``@job(name="respond", sequential=True)`` handler drives the LLM
    for you (see ``respond_with_llm``); the pipeline, activation,
    snapshot injection, and tool registration come from the base
    classes. Override ``render_query`` to read a non-default payload
    shape.

    Example::

        class MyUIWorker(UIWorker):
            @on_ui_event("nav_click")
            async def on_nav(self, message):
                view = message.payload.get("view")
                ...

            @tool
            async def answer(self, params, text: str):
                await self.respond_to_job(speak=text)
                await params.result_callback(None)

        worker = MyUIWorker("ui", llm=OpenAILLMService(api_key="..."))

    ## Activation default

    Unlike ``LLMWorker`` and ``LLMContextWorker`` (which default to
    ``active=False`` because voice handoff patterns require
    parent-driven activation), ``UIWorker`` defaults to ``active=True``.
    UIWorkers are typically always-on delegates with no equivalent of
    "the user is now talking to the UIWorker" — the worker activates as
    soon as its pipeline starts, registers its tools, and stays online
    to receive jobs. Pass ``active=False`` explicitly if you have a
    handoff use case.

    ## Single-flight job semantics

    A ``UIWorker`` owns a single ``LLMContext`` and one running pipeline
    (``LLMContextWorker`` builds ``[user_aggregator, llm,
    assistant_aggregator]``). Every LLM turn reads and mutates that one
    context, so two ``respond`` turns cannot run at once without
    interleaving their ``<ui_state>`` injections and corrupting history.
    Serialization comes from the framework: the built-in handler is
    ``@job(name="respond", sequential=True)``, so same-name requests
    queue and run one at a time in arrival order (e.g. when the voice
    LLM issues parallel tool calls, which pipecat runs concurrently by
    default).

    For this to hold across the full turn, ``respond_with_llm`` *spans
    the work*: it drives the LLM and then blocks on an internal future
    until a ``@tool`` calls ``respond_to_job``. The framework holds the
    per-name lock for the handler's whole lifetime, so the next
    ``respond`` request waits until the current turn is fully answered.
    A tool that never calls ``respond_to_job`` leaves the handler
    blocked and subsequent ``respond`` requests queued; that hang is an
    intentional, fast-surfacing signal of a missing terminator, and the
    requester's job timeout provides error-path liveness. Don't add a
    watchdog.

    Concurrency is per job name, not per worker. A *different*-named
    ``@job`` handler runs concurrently with ``respond`` — fine for work
    that does NOT touch the LLM context (e.g. a pure data fetch or UI
    action that replies via ``send_job_response`` directly), but two
    LLM-driving job types on one worker would race on the shared
    context. For genuinely parallel LLM work, run multiple UIWorkers.

    ## Visibility convention

    When the client captures snapshots with ``trackViewport`` enabled
    (the default), every node in the accessibility tree whose bounding
    rect sits fully outside the viewport carries ``"offscreen"`` in its
    ``state`` list. The rendered ``<ui_state>`` surfaces this as
    ``[offscreen]``. ``visible_nodes()`` returns the filtered subset
    the user is actually looking at right now. Workers should treat
    ``[offscreen]`` nodes as on-the-page-but-not-in-view, typically
    issuing a ``scroll_to`` command before acting on them.
    """

    #: Job name of the built-in LLM ``respond`` handler. Requesters
    #: dispatch with ``self.job(worker, name=UIWorker.DEFAULT_JOB_NAME,
    #: payload={"query": ...})``. Kept in sync with the literal in the
    #: ``@job(name="respond", ...)`` decorator below.
    DEFAULT_JOB_NAME = "respond"

    def __init__(
        self,
        name: str,
        *,
        llm: LLMService[Any],
        active: bool = True,
        defer_tool_frames: bool = True,
        context: LLMContext | None = None,
        user_params: LLMUserAggregatorParams | None = None,
        assistant_params: LLMAssistantAggregatorParams | None = None,
        inject_events: bool = True,
        auto_inject_ui_state: bool = True,
        keep_history: bool = False,
        prompt_guide: str | None = UI_STATE_PROMPT_GUIDE,
    ):
        """Initialize the UIWorker.

        Args:
            name: Unique name for this worker.
            llm: The LLM service.
            active: Whether the worker starts active. Defaults to
                ``True`` for ``UIWorker`` (vs. ``False`` on
                ``LLMWorker`` / ``LLMContextWorker``) because the
                canonical UIWorker role is an always-on delegate that
                should self-activate as soon as its pipeline starts.
                Pass ``active=False`` only if you have a handoff use
                case.
            defer_tool_frames: Forwarded to ``LLMContextWorker``. See
                ``LLMWorker`` for details.
            context: Optional pre-built ``LLMContext``. Forwarded to
                ``LLMContextWorker``. Note that any messages seeded
                here are part of the mutable job history and are
                cleared before each job when ``keep_history=False``
                (the default), since the reset replaces the entire
                message list. For durable UI / app instructions,
                pass them via the LLM service's ``system_instruction``
                instead, where they live outside the context message
                list and survive resets.
            user_params: Optional user-aggregator parameters.
                Forwarded to ``LLMContextWorker``.
            assistant_params: Optional assistant-aggregator parameters.
                Forwarded to ``LLMContextWorker``.
            prompt_guide: Wire-format guide appended to the LLM's
                ``system_instruction`` so it can parse the ``<ui_state>``
                and ``<ui_event>`` developer messages this worker injects.
                Defaults to ``UI_STATE_PROMPT_GUIDE``; pass your own string
                to override it, or ``None`` to disable. It is appended
                *after* the LLM's existing system instruction (so put your
                app prompt there as usual) and, living in
                ``system_instruction`` rather than the message list, it
                survives the per-job context reset.
            inject_events: Whether to auto-append each UI event to the
                LLM context as a ``<ui_event>`` developer message.
                Defaults to True. Override ``render_ui_event`` to change
                the injected content, or set this to False to disable.
            auto_inject_ui_state: When True (the default), the latest
                ``<ui_state>`` snapshot is appended to the LLM context
                just before every inference (via the LLM's
                ``on_before_process_frame`` hook), so the worker always
                reasons over the current screen. Set to False to manage
                injection yourself with ``inject_ui_state()``.
            keep_history: When False (the default), the LLM context is
                cleared at the start of every job. Each job starts
                from an empty messages list, the current ``<ui_state>``
                is injected, and the user's query follows. Best for
                the canonical stateless-delegate role where the voice
                worker owns dialog state and the UI worker's job is
                "given the current screen, do something." When True,
                the conversation history accumulates across jobs
                (queries, prior ``<ui_state>`` blocks, tool calls,
                responses) so the LLM can reason over multi-turn
                references like "show me the next one" or "tell me
                about the Pro version of that." History accumulation
                grows token usage and can confuse smaller models when
                multiple ``<ui_state>`` snapshots are present at once;
                opt in only when the dialog continuity is worth the
                cost. Apps in ``keep_history=True`` mode that
                occasionally want to clear can call
                ``await self.reset_context()``.

                Note: in ``keep_history=False`` mode any messages
                pre-seeded via ``context=`` are also cleared on the
                first job, since the reset replaces the entire
                message list. Durable UI / app instructions belong
                in the LLM service's ``system_instruction`` setting
                (which is sent at API call time and is not touched
                by the context reset). The UI wire-format guide is
                appended there automatically (see ``prompt_guide``), so
                keep your app's durable instructions in
                ``system_instruction`` too. Use ``keep_history=True`` if
                the seeded messages genuinely need to live in the
                conversation history.
        """
        super().__init__(
            name,
            llm=llm,
            active=active,
            defer_tool_frames=defer_tool_frames,
            context=context,
            user_params=user_params,
            assistant_params=assistant_params,
        )
        # Auto-append the UI wire-format guide to the LLM's system
        # instruction so the author doesn't have to concatenate it manually
        # and it survives the per-job context reset. Pass a string to
        # ``prompt_guide`` to override the text, or ``None`` to disable.
        if prompt_guide:
            self.llm.append_system_instruction(prompt_guide)
        self._inject_events = inject_events
        self._auto_inject_ui_state = auto_inject_ui_state
        self._keep_history = keep_history
        self._ui_event_handlers = _collect_ui_event_handlers(self)
        # Latest accessibility snapshot received from the client. Updated
        # in ``on_bus_message`` when a ``__ui_snapshot`` event arrives.
        # Rendered into LLM context via ``inject_ui_state``.
        self._latest_snapshot: dict[str, Any] | None = None
        # Job currently being processed by this worker. Set in
        # ``respond_with_llm``, cleared when the job completes. Lets
        # ``@tool`` methods (and the mixin tools) close out the job
        # without having to thread the job id through every call.
        self._current_job: BusJobRequestMessage | None = None
        # Resolved by ``respond_to_job`` to hand the result back to the
        # in-flight ``respond_with_llm`` handler, which then sends the
        # job response. See the "Single-flight job semantics" section
        # in the class docstring.
        self._pending: asyncio.Future | None = None
        # Registry of in-flight user job groups dispatched by this
        # worker (see ``user_job_group``). Keyed by ``job_id``.
        # ``on_bus_message`` consults this to decide which job
        # update / response messages should be forwarded to the
        # client as ``ui-task`` envelopes.
        self._user_job_groups: dict[str, _UserJobGroupRegistration] = {}

        # Auto-inject the current ``<ui_state>`` snapshot into the context just
        # before each inference. Driven by the LLM's ``on_before_process_frame``
        # so it fires whenever the worker runs its LLM (e.g. a ``respond`` job),
        # appending the snapshot to the same context the request is built from.
        # The snapshot is a normal, persistent developer message; growth is
        # managed by ``keep_history`` + context summarization.
        @self.llm.event_handler("on_before_process_frame")
        async def _inject_ui_state(_llm, frame):
            if not (self._auto_inject_ui_state and isinstance(frame, LLMContextFrame)):
                return
            # Only inject on a user-turn-initiating inference, not the follow-up
            # inference the LLM runs after a tool result (which would stack a
            # duplicate ``<ui_state>`` within the same turn).
            if not _is_user_turn(frame.context):
                return
            content = self.render_ui_state()
            if content:
                frame.context.add_message({"role": "developer", "content": content})

    async def send_command(self, name: str, payload: Any = None) -> None:
        """Send a named UI command to the client.

        Publishes a ``BusUICommandMessage`` which the native UI bridge
        in ``PipelineWorker`` translates into an ``RTVIUICommandFrame``
        on the pipeline. Client-side handlers subscribed to
        ``RTVIEvent.UICommand`` (or React's ``useUICommandHandler``)
        dispatch on the command name.

        Args:
            name: App-defined command name (e.g. ``"toast"``,
                ``"navigate"``, or any app-specific name).
            payload: One of:

                - A pydantic ``BaseModel`` instance (including the
                  built-in command models in
                  ``pipecat.processors.frameworks.rtvi.models``).
                  Converted to a plain dict with ``model_dump()``.
                - A dataclass instance. Converted to a plain dict with
                  ``dataclasses.asdict``.
                - A ``dict`` forwarded as-is.
                - ``None``, forwarded as an empty dict.
        """
        if payload is None:
            serialized: Any = {}
        elif isinstance(payload, BaseModel):
            serialized = payload.model_dump()
        elif is_dataclass(payload) and not isinstance(payload, type):
            serialized = asdict(payload)
        else:
            serialized = payload

        await self.send_bus_message(
            BusUICommandMessage(
                source=self.name,
                target=None,
                command_name=name,
                payload=serialized,
            )
        )

    async def scroll_to(self, ref: str) -> None:
        """Dispatch a standard ``scroll_to`` UI command for the given ref.

        Convenience wrapper around ``send_command("scroll_to",
        ScrollTo(ref=ref))``. Useful when composing custom ``@tool``
        methods that bundle visual actions with a spoken reply (see
        ``ReplyToolMixin`` for the canonical shape).

        Note this is a regular instance method, not an LLM tool.
        Subclasses that want to expose it to the LLM should write
        their own ``@tool`` method that calls
        ``await super().scroll_to(ref)``.

        Args:
            ref: Snapshot ref like ``"e42"`` from the most recent
                ``<ui_state>``.
        """
        await self.send_command("scroll_to", ScrollTo(ref=ref))

    async def highlight(self, ref: str) -> None:
        """Dispatch a standard ``highlight`` UI command for the given ref.

        Convenience wrapper around ``send_command("highlight",
        Highlight(ref=ref))``. Same pattern as ``scroll_to``: a plain
        instance method, not an LLM tool. Compose into a custom
        ``@tool`` body, or use ``ReplyToolMixin`` for the standard
        shape.

        Args:
            ref: Snapshot ref like ``"e42"`` from the most recent
                ``<ui_state>``.
        """
        await self.send_command("highlight", Highlight(ref=ref))

    async def select_text(
        self,
        ref: str,
        *,
        start_offset: int | None = None,
        end_offset: int | None = None,
    ) -> None:
        """Dispatch a standard ``select_text`` UI command for the given ref.

        Convenience wrapper around ``send_command("select_text",
        SelectText(...))``. Same pattern as ``scroll_to`` and
        ``highlight``: a plain instance method, not an LLM tool.
        Compose into a custom ``@tool`` body for apps that want to
        point at content via the page's text selection (deixis).

        With ``start_offset`` / ``end_offset`` set, the client's
        standard handler selects a sub-range of the element's text.
        With both ``None`` (the default), the entire element's
        contents are selected. The offsets are character offsets over
        the element's concatenated ``textContent``.

        Args:
            ref: Snapshot ref like ``"e42"`` from the most recent
                ``<ui_state>``.
            start_offset: Optional character offset where the
                selection should start. Pass with ``end_offset`` to
                select a sub-range.
            end_offset: Optional character offset where the selection
                should end (exclusive).
        """
        await self.send_command(
            "select_text",
            SelectText(ref=ref, start_offset=start_offset, end_offset=end_offset),
        )

    async def click(self, ref: str) -> None:
        """Dispatch a standard ``click`` UI command for the given ref.

        Convenience wrapper around ``send_command("click",
        Click(ref=ref))``. Same pattern as the other helpers: a plain
        instance method, not an LLM tool. Use inside custom ``@tool``
        bodies for state-changing form actions like checkboxes,
        radio buttons, and submit buttons.

        The standard client handler silently no-ops on ``disabled``
        targets so the worker can't bypass UI affordances meant to be
        user-controlled.

        Args:
            ref: Snapshot ref like ``"e42"`` from the most recent
                ``<ui_state>``.
        """
        await self.send_command("click", Click(ref=ref))

    async def set_input_value(
        self,
        ref: str,
        value: str,
        *,
        replace: bool = True,
    ) -> None:
        """Dispatch a standard ``set_input_value`` UI command.

        Convenience wrapper around ``send_command("set_input_value",
        SetInputValue(...))``. Same pattern as the other helpers: a
        plain instance method, not an LLM tool. Use inside custom
        ``@tool`` bodies for filling text inputs and textareas.

        With ``replace=True`` (the default) the field's existing
        value is overwritten. With ``replace=False`` the value is
        appended (useful for continuing a long answer in a textarea).

        Args:
            ref: Snapshot ref like ``"e42"`` of the input/textarea.
            value: Text to write into the field.
            replace: When True, overwrite the existing value. When
                False, append to it. Defaults to True.
        """
        await self.send_command(
            "set_input_value",
            SetInputValue(ref=ref, value=value, replace=replace),
        )

    async def on_bus_message(self, message: BusMessage) -> None:
        """Dispatch UI events alongside base lifecycle handling."""
        await super().on_bus_message(message)

        # Forward job lifecycle for user-facing job groups before
        # touching anything else. This is independent of UI event
        # handling and may fire on messages targeted at this worker
        # (the requester) for groups it dispatched.
        if isinstance(message, (BusJobUpdateMessage, BusJobUpdateUrgentMessage)):
            await self._maybe_forward_job_update(message)
            return
        if isinstance(message, (BusJobResponseMessage, BusJobResponseUrgentMessage)):
            await self._maybe_forward_job_completed(message)
            return

        if not isinstance(message, BusUIEventMessage):
            return
        if message.target and message.target != self.name:
            return

        # Reserved snapshot event: store and return without dispatch or
        # ``<ui_event>`` injection. Apps render via ``inject_ui_state``.
        if message.event_name == _UI_SNAPSHOT_BUS_EVENT_NAME:
            if isinstance(message.payload, dict):
                self._latest_snapshot = message.payload
            return

        # Reserved cancel event: route to ``cancel_job_group`` for the
        # registered user job group. Honored only when the group was
        # registered with ``cancellable=True``.
        if message.event_name == _UI_CANCEL_TASK_BUS_EVENT_NAME:
            await self._handle_cancel_job_event(message)
            return

        await self._handle_ui_event(message)

    @property
    def current_job(self) -> BusJobRequestMessage | None:
        """The job this worker is currently processing, or ``None`` when idle.

        Set when ``respond_with_llm`` starts and cleared when the job
        completes. Lets ``@tool`` methods inspect the in-flight job
        without threading the message through every call.
        """
        return self._current_job

    @job(name="respond", sequential=True)
    async def _respond_job(self, message: BusJobRequestMessage) -> None:
        await self.respond_with_llm(message)

    def render_query(self, message: BusJobRequestMessage) -> str:
        """Extract the user's query text from a job request.

        Override to read a different payload shape. The returned string
        is appended to the LLM context as a user message before the LLM
        runs. The default reads ``payload["query"]``.

        Args:
            message: The inbound job request.

        Returns:
            The query text to feed into the LLM.
        """
        return (message.payload or {}).get("query", "")

    async def respond_with_llm(self, message: BusJobRequestMessage) -> None:
        """Run one LLM turn for a job and respond when a tool completes it.

        Records the in-flight job for ``respond_to_job`` to close out,
        clears the LLM context when ``keep_history=False``, appends the
        rendered query, and runs the LLM. Then blocks until a ``@tool``
        calls ``respond_to_job``, and sends that result as the job
        response. The current ``<ui_state>`` snapshot is injected by the
        shared ``on_before_process_frame`` hook just before the inference.

        This is the body of the built-in ``@job(name="respond",
        sequential=True)`` handler. Because it spans the full LLM
        round-trip, the framework's per-name lock serializes same-name
        ``respond`` requests across the whole turn (see "Single-flight
        job semantics" in the class docstring). Subclasses that want a
        differently named LLM job can register their own
        ``@job(name=..., sequential=True)`` handler that calls this.
        """
        self._current_job = message
        self._pending = asyncio.get_running_loop().create_future()
        try:
            if not self._keep_history:
                await self.reset_context()
            await self.queue_frame(
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": self.render_query(message)}],
                    run_llm=True,
                )
            )
            result = await self._pending
            await self.send_job_response(
                message.job_id, response=result["response"], status=result["status"]
            )
        finally:
            self._current_job = None
            self._pending = None

    async def reset_context(self) -> None:
        """Clear the LLM conversation history.

        Replaces all messages in the running context with an empty
        list. The system prompt (set on the LLM service via
        ``system_instruction``) is unaffected. Messages pre-seeded
        via ``context=`` on construction live in the same mutable
        message list and ARE cleared, so anything that needs to
        survive resets (durable instructions, prompt guides) belongs
        in ``system_instruction`` rather than in seed messages.

        Implemented via ``LLMMessagesUpdateFrame``, which the context
        aggregator processes in pipeline order alongside other
        context-modifying frames. Apps in ``keep_history=True`` mode
        call this when they want to deliberately start over (e.g.,
        the user said "start fresh"). Apps in the default
        ``keep_history=False`` mode don't need to call this; the
        per-job reset runs automatically.
        """
        await self.queue_frame(LLMMessagesUpdateFrame(messages=[], run_llm=False))

    async def respond_to_job(
        self,
        response: dict | None = None,
        *,
        speak: str | None = None,
        status: JobStatus = JobStatus.COMPLETED,
    ) -> None:
        """Complete the in-flight job this worker is processing.

        Hands ``response`` (with ``speak`` merged in) to the
        ``respond_with_llm`` handler waiting on the current job, which
        sends it as the job response. Typically called from a ``@tool``
        once the worker has decided how to answer.

        ``speak`` is the convention the SDK demos use for "text the
        voice worker should hand verbatim to TTS". When provided it's
        merged into the response dict as ``{"speak": speak}``.
        Apps that don't follow the convention can pass a fully formed
        ``response`` dict instead and leave ``speak`` unset.

        No-op when there is no job in flight (e.g. the tool was
        invoked outside a job dispatch) or when the job has already
        been responded to.

        Args:
            response: Result data dict. Merged with the ``speak`` key
                when ``speak`` is provided.
            speak: Optional short text for verbatim TTS. Omit (or pass
                ``None``) to leave the response without a ``speak``
                key, signaling to the voice worker that this turn
                completes silently.
            status: Completion status. Defaults to
                ``JobStatus.COMPLETED``.
        """
        pending = self._pending
        if pending is None or pending.done():
            return
        payload: dict = dict(response) if response else {}
        if speak is not None:
            payload["speak"] = speak
        pending.set_result({"response": payload, "status": status})

    def user_job_group(
        self,
        *worker_names: str,
        name: str | None = None,
        payload: dict | None = None,
        timeout: float | None = None,
        cancel_on_error: bool = True,
        label: str | None = None,
        cancellable: bool = True,
    ) -> UserJobGroupContext:
        """Dispatch a job group whose lifecycle is forwarded to the client.

        Behaves exactly like ``job_group(...)`` but additionally emits
        ``ui-task`` envelopes that the client's task reducer consumes.
        Use this for any user-initiated work that fans out to workers
        and that the user should be able to see (and optionally cancel)
        on screen.

        Workers don't need to change. Any ``send_job_update`` they
        emit against the group's ``job_id`` is forwarded automatically
        as a ``task_update`` envelope, and their final response is
        forwarded as ``task_completed``.

        Args:
            *worker_names: Names of the workers to send the job to.
            name: Optional job name for routing to named ``@job``
                handlers on the workers.
            payload: Optional structured data describing the work.
            timeout: Optional timeout in seconds covering both the
                ready-wait and job execution.
            cancel_on_error: Whether to cancel the group if a worker
                errors. Defaults to True.
            label: Optional human-readable label surfaced to the
                client. The client UI uses it to title the in-flight
                task card.
            cancellable: Whether the client may request cancellation
                of this group via the reserved ``__cancel_task``
                event. Defaults to True.

        Returns:
            A ``UserJobGroupContext`` to use with ``async with``.

        Example::

            async with self.user_job_group(
                "researcher_a", "researcher_b",
                payload={"query": query},
                label=f"Research: {query}",
            ) as tg:
                async for event in tg:
                    ...
        """
        for worker_name in worker_names:
            if not isinstance(worker_name, str):
                raise TypeError(
                    f"{self} Expected worker name as str, got {type(worker_name).__name__}"
                )
        return UserJobGroupContext(
            self,
            worker_names,
            name=name,
            payload=payload,
            timeout=timeout,
            cancel_on_error=cancel_on_error,
            label=label,
            cancellable=cancellable,
        )

    async def start_user_job_group(
        self,
        *worker_names: str,
        name: str | None = None,
        payload: dict | None = None,
        timeout: float | None = None,
        cancel_on_error: bool = True,
        label: str | None = None,
        cancellable: bool = True,
    ) -> str:
        """Fire-and-forget version of ``user_job_group``.

        Dispatches a user job group in the background and returns
        immediately. The SDK manages the asyncio task that holds the
        ``user_job_group`` context open while workers run, so callers
        don't need to spawn one themselves. All lifecycle events
        (``group_started``, ``task_update``, ``task_completed``,
        ``group_completed``) are forwarded to the client as usual.

        Use this when an LLM ``@tool`` body wants to kick off a job
        group and return immediately so the voice worker unblocks.
        Use ``user_job_group`` (the context manager) when the caller
        wants to consume worker events inline (``async for event in
        tg``) or react to results before returning.

        Worker exceptions inside the dispatched context are logged
        but do not propagate; cancellation works the same way it
        does for the context-manager form (the user clicks Cancel,
        the SDK turns it into ``cancel_job_group``).

        Args:
            *worker_names: Names of the workers to send the job to.
            name: Optional job name for routing to named ``@job``
                handlers on the workers.
            payload: Optional structured data describing the work.
            timeout: Optional timeout in seconds covering both the
                ready-wait and job execution.
            cancel_on_error: Whether to cancel the group if a worker
                errors. Defaults to True.
            label: Optional human-readable label surfaced to the
                client. The client UI uses it to title the in-flight
                task card.
            cancellable: Whether the client may request cancellation
                of this group via the reserved ``__cancel_task``
                event. Defaults to True.

        Returns:
            The ``job_id`` of the dispatched group. Useful if the
            caller wants to track it (e.g. to cancel programmatically
            via ``cancel_job_group(job_id)``).

        Example::

            @tool
            async def reply(self, params, answer, research_query=None):
                if research_query:
                    await self.start_user_job_group(
                        "wikipedia", "news", "scholar",
                        payload={"query": research_query},
                        label=f"Research: {research_query}",
                    )
                await self.respond_to_job(speak=answer)
                await params.result_callback(None)
        """
        ctx = self.user_job_group(
            *worker_names,
            name=name,
            payload=payload,
            timeout=timeout,
            cancel_on_error=cancel_on_error,
            label=label,
            cancellable=cancellable,
        )
        # Enter the context now so the caller has a valid job_id and
        # the ``group_started`` envelope has fired before we return.
        # The body and exit run in a background asyncio task so the
        # caller doesn't await worker completion.
        await ctx.__aenter__()
        job_id = ctx.job_id

        async def _run_to_completion() -> None:
            # Drain the event stream so __aexit__ sees a fully
            # consumed group, matching what ``async with ... : pass``
            # does. Cancellation and worker errors are expected exits
            # for fire-and-forget groups: the client already learned
            # via the group_completed envelope, so we log at debug.
            iteration_exc: BaseException | None = None
            try:
                async for _ in ctx:
                    pass
            except Exception as e:
                iteration_exc = e

            try:
                if iteration_exc is None:
                    await ctx.__aexit__(None, None, None)
                else:
                    await ctx.__aexit__(
                        type(iteration_exc),
                        iteration_exc,
                        iteration_exc.__traceback__,
                    )
            except JobGroupError as e:
                logger.debug(
                    f"UIWorker '{self.name}': background user job group {job_id} ended: {e}"
                )
            except Exception as e:
                logger.warning(
                    f"UIWorker '{self.name}': background user job group {job_id} failed: {e}"
                )

        self.create_task(
            _run_to_completion(),
            f"{self.name}::user_job_group::{job_id}",
        )
        return job_id

    def _register_user_job_group(
        self,
        *,
        job_id: str,
        worker_names: list[str],
        label: str | None,
        cancellable: bool,
    ) -> None:
        """Register an in-flight user job group for lifecycle forwarding.

        Called from ``UserJobGroupContext.__aenter__``. Subsequent
        ``BusJobUpdateMessage`` / ``BusJobResponseMessage`` whose
        ``job_id`` matches this entry will be forwarded to the client.
        """
        if job_id in self._user_job_groups:
            logger.warning(
                f"UIWorker '{self.name}': user job group {job_id} already registered; overwriting"
            )
        self._user_job_groups[job_id] = _UserJobGroupRegistration(
            worker_names=list(worker_names),
            label=label,
            cancellable=cancellable,
        )

    def _unregister_user_job_group(self, job_id: str) -> None:
        """Remove a user job group from the forwarding registry.

        Called from ``UserJobGroupContext.__aexit__``. After this,
        late-arriving updates or responses for the group are not
        forwarded.
        """
        self._user_job_groups.pop(job_id, None)

    async def _maybe_forward_job_update(
        self, message: BusJobUpdateMessage | BusJobUpdateUrgentMessage
    ) -> None:
        """Forward a worker update for a registered user job group.

        No-op if the message's ``job_id`` is not registered.
        """
        if message.job_id not in self._user_job_groups:
            return
        await self.send_bus_message(
            BusUITaskUpdateMessage(
                source=self.name,
                target=None,
                task_id=message.job_id,
                agent_name=message.source,
                data=message.update,
                at=int(time.time() * 1000),
            )
        )

    async def _maybe_forward_job_completed(
        self, message: BusJobResponseMessage | BusJobResponseUrgentMessage
    ) -> None:
        """Forward a worker response for a registered user job group.

        No-op if the message's ``job_id`` is not registered.
        """
        if message.job_id not in self._user_job_groups:
            return
        await self.send_bus_message(
            BusUITaskCompletedMessage(
                source=self.name,
                target=None,
                task_id=message.job_id,
                agent_name=message.source,
                status=str(message.status),
                response=message.response,
                at=int(time.time() * 1000),
            )
        )

    async def _handle_cancel_job_event(self, message: BusUIEventMessage) -> None:
        """Translate a client ``__cancel_task`` event into ``cancel_job_group``.

        Looks up the registered group and calls
        ``cancel_job_group(job_id, reason)``. Ignores the request
        silently if the group is unknown or was registered with
        ``cancellable=False``.
        """
        payload = message.payload if isinstance(message.payload, dict) else {}
        job_id = payload.get("task_id")
        if not isinstance(job_id, str) or not job_id:
            logger.warning(
                f"UIWorker '{self.name}': received {_UI_CANCEL_TASK_BUS_EVENT_NAME} "
                "with no task_id; ignoring"
            )
            return
        registration = self._user_job_groups.get(job_id)
        if registration is None:
            logger.debug(
                f"UIWorker '{self.name}': {_UI_CANCEL_TASK_BUS_EVENT_NAME} for "
                f"unknown task_id {job_id}; ignoring"
            )
            return
        if not registration.cancellable:
            logger.debug(
                f"UIWorker '{self.name}': {_UI_CANCEL_TASK_BUS_EVENT_NAME} for "
                f"non-cancellable group {job_id}; ignoring"
            )
            return
        reason = payload.get("reason")
        if reason is not None and not isinstance(reason, str):
            reason = None
        await self.cancel_job_group(job_id, reason=reason or "cancelled by user")

    def render_ui_state(self) -> str:
        """Render the latest accessibility snapshot as a ``<ui_state>`` block.

        Produces Playwright-MCP-style indented text with stable element
        refs. Apps inject the output via ``inject_ui_state()`` when they
        want the LLM to see what's on screen.

        When the snapshot carries a current text selection, a nested
        ``<selection ref="...">...</selection>`` block is appended
        inside ``<ui_state>`` so the LLM can resolve deictic references
        ("this paragraph", "what I selected") against on-page content.

        Override to customize the rendered form. Returns an empty
        string if no snapshot has been received yet.
        """
        if not self._latest_snapshot:
            return ""
        root = self._latest_snapshot.get("root")
        if not isinstance(root, dict):
            return ""
        lines = ["<ui_state>"]
        _render_node(root, depth=0, lines=lines)
        selection = self._latest_snapshot.get("selection")
        if isinstance(selection, dict):
            _render_selection(selection, lines)
        lines.append("</ui_state>")
        return "\n".join(lines)

    def visible_nodes(self) -> list[dict[str, Any]]:
        """Return the snapshot nodes the user is currently looking at.

        Walks the latest snapshot and returns a flat list of every
        node whose ``state`` does not contain ``"offscreen"``. Useful
        for apps that want to reason about visible interactables
        without scanning the rendered ``<ui_state>`` text.

        Ordering follows a depth-first traversal of the snapshot,
        matching the order in ``<ui_state>``. Returns an empty list
        when no snapshot has been received yet.
        """
        if not self._latest_snapshot:
            return []
        root = self._latest_snapshot.get("root")
        if not isinstance(root, dict):
            return []
        out: list[dict[str, Any]] = []
        _collect_visible(root, out)
        return out

    async def inject_ui_state(self) -> None:
        """Append the latest ``<ui_state>`` block to the LLM context.

        No-op when no snapshot has been received. Frame has
        ``run_llm=False`` — the snapshot is context, not a user turn.
        """
        content = self.render_ui_state()
        if not content:
            return
        await self.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": content}],
                run_llm=False,
            )
        )

    def render_ui_event(self, message: BusUIEventMessage) -> str:
        """Render a UI event as a string for LLM context injection.

        Override to customize the injected content. The default wraps
        the event in a single ``<ui_event>`` XML tag with a ``name``
        attribute and a JSON-encoded payload as inner text.

        Args:
            message: The UI event to render.

        Returns:
            A string to append to the LLM context as a developer message.
        """
        payload_repr = json.dumps(message.payload, default=str)
        return f'<ui_event name="{message.event_name}">{payload_repr}</ui_event>'

    async def _handle_ui_event(self, message: BusUIEventMessage) -> None:
        """Inject the event into LLM context, then dispatch to the handler.

        Injection runs synchronously first so the ``<ui_event>``
        developer message lands in the context before any side effects
        the handler triggers. The matching ``@on_ui_event`` handler
        then runs in its own asyncio task so the bus dispatcher isn't
        held open while the handler awaits downstream work (job
        requests, network calls). Events with no registered handler
        are a no-op after injection.
        """
        if self._inject_events:
            content = self.render_ui_event(message)
            if content:
                await self.queue_frame(
                    LLMMessagesAppendFrame(
                        messages=[{"role": "developer", "content": content}],
                        run_llm=False,
                    )
                )

        handler = self._ui_event_handlers.get(message.event_name)
        if handler is None:
            return

        # Handlers run in their own asyncio task so the bus dispatcher
        # is never held open while a handler awaits downstream work
        # (job requests, network calls, etc.). Same pattern as ``@job``.
        self.create_task(
            handler(message),
            f"{self.name}::ui_event_{message.event_name}",
        )


def _is_user_turn(context: LLMContext) -> bool:
    """Whether the context's last message is the user's turn.

    Distinguishes a fresh user-turn inference (tail is the user message) from
    the follow-up inference the LLM runs after a tool result (tail is the tool
    result / assistant output), so the ``<ui_state>`` snapshot is injected once
    per turn rather than again on each tool round.
    """
    messages = context.messages
    if not messages:
        return False
    last = messages[-1]
    return isinstance(last, dict) and last.get("role") == "user"


def _collect_visible(node: dict[str, Any], out: list[dict[str, Any]]) -> None:
    """Depth-first collect nodes whose state does not include offscreen."""
    state = node.get("state")
    is_offscreen = isinstance(state, list) and "offscreen" in state
    if not is_offscreen:
        out.append(node)
    children = node.get("children")
    if isinstance(children, list):
        for child in children:
            if isinstance(child, dict):
                _collect_visible(child, out)


def _render_node(node: dict[str, Any], *, depth: int, lines: list[str]) -> None:
    """Render one A11yNode dict as Playwright-MCP-style indented text.

    Format per node::

        - role "name" [level=N] [cols=N] [rows=N] [state1] [state2] [ref=eN]:

    Trailing ``:`` when the node has children. ``name``, ``level``,
    grid dims, and state tags are emitted only when present on the
    node.
    """
    role = node.get("role", "generic")
    name = node.get("name")
    value = node.get("value")
    state = node.get("state") or []
    level = node.get("level")
    colcount = node.get("colcount")
    rowcount = node.get("rowcount")
    ref = node.get("ref", "")
    children = node.get("children") or []

    parts: list[str] = [f"- {role}"]
    if isinstance(name, str) and name:
        parts.append(f'"{name}"')
    if isinstance(value, str) and value:
        parts.append(f'= "{value}"')
    if isinstance(level, int):
        parts.append(f"[level={level}]")
    if isinstance(colcount, int):
        parts.append(f"[cols={colcount}]")
    if isinstance(rowcount, int):
        parts.append(f"[rows={rowcount}]")
    if isinstance(state, list):
        for s in state:
            if isinstance(s, str) and s:
                parts.append(f"[{s}]")
    if isinstance(ref, str) and ref:
        parts.append(f"[ref={ref}]")

    indent = "  " * depth
    line = indent + " ".join(parts)
    if children:
        line += ":"
    lines.append(line)

    if isinstance(children, list):
        for child in children:
            if isinstance(child, dict):
                _render_node(child, depth=depth + 1, lines=lines)


def _render_selection(selection: dict[str, Any], lines: list[str]) -> None:
    """Render an ``A11ySelection`` dict as a ``<selection>`` block.

    Emitted at the root of ``<ui_state>`` (no leading indent) so the
    LLM can spot it without parsing the tree::

        <selection ref="e42">
        the actual selected text
        </selection>

    No-op when the selection lacks a ``ref`` or ``text``.
    """
    ref = selection.get("ref")
    text = selection.get("text")
    if not isinstance(ref, str) or not ref:
        return
    if not isinstance(text, str) or not text:
        return
    lines.append(f'<selection ref="{ref}">')
    lines.append(text)
    lines.append("</selection>")
