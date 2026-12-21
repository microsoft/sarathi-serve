from unittest.mock import patch

from sarathi.core.datatypes.sampling_params import SamplingParams
from sarathi.core.datatypes.sequence import Sequence
from sarathi.core.datatypes.sequence_status import SequenceStatus


def test_recompute_preserves_first_prefill_time():
    seq = Sequence("1", "prompt", [1, 2], 16, 99, 10.0, SamplingParams())
    with patch("sarathi.core.datatypes.sequence_state.time") as clock:
        clock.monotonic.return_value = 11.0
        seq.set_status(SequenceStatus.RUNNING)
        seq.update_prompt_tokens_processed(1)
        assert seq.state.e2e_prefill_time is None

        clock.monotonic.return_value = 12.0
        seq.update_prompt_tokens_processed(1)
        seq.append_token_id(3)
        seq.set_status(SequenceStatus.PAUSED)
        assert seq.state.e2e_prefill_time == 2.0

        seq.reset_for_recompute()
        clock.monotonic.return_value = 15.0
        seq.set_status(SequenceStatus.RUNNING)
        seq.update_prompt_tokens_processed(3)
        seq.append_token_id(4)
        seq.set_status(SequenceStatus.PAUSED)

        clock.monotonic.return_value = 16.0
        seq.set_status(SequenceStatus.FINISHED_STOPPED)

    assert seq.state.num_restarts == 1
    assert seq.state.e2e_prefill_time == 2.0
    assert seq.state.prefill_execution_plus_preemption_time == 1.0
    assert seq.state.decode_execution_plus_preemption_time == 4.0
