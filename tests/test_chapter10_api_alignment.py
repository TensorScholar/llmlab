"""Regression tests pinning the repository API to the published Chapter 10 listings."""
from __future__ import annotations

import hashlib
import inspect
import uuid
from datetime import datetime, timedelta, timezone

from llmlab.durable.cas import (
    ConcurrencyConflict,
    LeaseLost,
    RetryFromVersion,
    Transition,
)
from llmlab.durable.envelope import authorize
from llmlab.durable.idempotency import (
    ProviderCapability,
    UnknownOutcomeError,
    UnknownSideEffectOutcome,
    execute_idempotent_effect,
)
from llmlab.durable.suspension import (
    RESUME_DOMAIN,
    RESUMPTION_DOMAIN,
    issue_resumption_token,
)


def test_resumption_token_matches_chapter_10_listing() -> None:
    """Verify the chapter's domain literal, nonce framing, and keyword-only signature."""
    assert RESUME_DOMAIN == b"llmlab/resume-token/v1"
    assert RESUMPTION_DOMAIN == RESUME_DOMAIN

    nonce = "ab" * 16
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ticket = issue_resumption_token(
        b"k" * 32,
        workflow_id=uuid.uuid4(),
        branch_id="main",
        step=0,
        version=1,
        audience="reviewer",
        suspended_at=now,
        expires_at=now + timedelta(hours=1),
        nonce_hex=nonce,
    )

    assert ticket.raw_token.startswith(f"{nonce}.")
    assert ticket.nonce_hex == nonce
    assert ticket.audience == "reviewer"
    assert ticket.token_digest == hashlib.sha256(ticket.raw_token.encode("utf-8")).digest()

    signature = inspect.signature(issue_resumption_token)
    assert signature.parameters["secret"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    for name, parameter in signature.parameters.items():
        if name != "secret":
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_transition_cas_params_and_conflict_exception_aliases() -> None:
    """Verify cas_params() and the message/keyword constructor forms used by the chapter."""
    transition = Transition(
        workflow_id=uuid.uuid4(),
        branch_id="main",
        expected_version=1,
        step=1,
        node_id="charge_card",
        graph_digest="a" * 64,
        fencing_token=1,
        state_payload={"amount_usd": 49},
    )
    assert transition.cas_params() == transition.head_params()
    assert set(transition.cas_params()) == {
        "workflow_id",
        "branch_id",
        "expected_version",
        "fencing_token",
    }

    lease_lost = LeaseLost("Worker fencing token superseded.")
    assert str(lease_lost) == "Worker fencing token superseded."
    assert isinstance(lease_lost, ConcurrencyConflict)

    retry = RetryFromVersion(
        latest_version=2,
        head_checkpoint_id=uuid.uuid4(),
        head_state={"visited_docs": ["doc_1"]},
    )
    assert retry.current_version == 2
    assert retry.latest_version == 2
    assert retry.current_state_payload == {"visited_docs": ["doc_1"]}
    assert retry.head_state == retry.current_state_payload
    assert isinstance(retry, ConcurrencyConflict)


def test_provider_capability_values_and_unknown_outcome_error() -> None:
    """Verify serialized capability values and the RuntimeError-based ambiguity error."""
    assert ProviderCapability.IDEMPOTENT_BY_KEY.value == "idempotent_by_key"
    assert ProviderCapability.STATUS_QUERYABLE.value == "status_queryable"
    assert ProviderCapability.NON_IDEMPOTENT.value == "non_idempotent"

    assert issubclass(UnknownOutcomeError, RuntimeError)
    assert UnknownSideEffectOutcome is UnknownOutcomeError

    error = UnknownOutcomeError(effect_key="a" * 64, intent_payload={"cents": 5000})
    assert error.effect_key == "a" * 64
    assert error.side_effect_key == "a" * 64
    assert error.intent_payload == {"cents": 5000}


def test_authorize_requires_authenticated_sender_and_directory() -> None:
    """Verify the sender-spoofing bypass is closed by required keyword-only arguments."""
    signature = inspect.signature(authorize)
    for name in ("authenticated_sender", "directory"):
        parameter = signature.parameters[name]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty


def test_execute_idempotent_effect_accepts_chapter_10_aliases() -> None:
    """Verify every spelling used by the chapter and repository is accepted."""
    parameters = inspect.signature(execute_idempotent_effect).parameters
    for name in (
        "engine",
        "checkpoint_id",
        "anchor_checkpoint_id",
        "provider_call",
        "dispatch_rpc",
        "status_Reconciler",
        "query_status_rpc",
    ):
        assert name in parameters
