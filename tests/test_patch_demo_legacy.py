"""The runtime demo patch for the mirage 3b0132d demo, which E1 runs on."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "mpk"))
import patch_demo  # noqa: E402

LEGACY_FIXTURE = '''
import argparse
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    try:
        world_size, rank = 1, 0
    except ImportError:
        pass
    code_text, question = "x", "y"
    prompt = code_text + "\\n" + question
    num_workers = 64
    mpk = dict(
            meta_tensors=[step, tokens, num_new_tokens],
            eos_token_id=model.config.eos_token_id,
    )
    for i in range(1):
        if args.use_mirage:
            if spec_decode_config:
                mpk.single_batch_extend_attention_layer(
                    input=None)
    if args.use_mirage:
        mpk.compile(output_dir=args.output_dir)
    if world_size > 1:
        dist.destroy_process_group()
'''


def test_legacy_demo_gets_the_runner_flags():
    out = patch_demo.patch_source(LEGACY_FIXTURE)
    compile(out, "legacy_demo", "exec")
    for flag in ("--prompt", "--save-tokens", "--max-new-tokens", "--ignore-eos",
                 "--max-num-batched-tokens", "--max-num-batched-requests"):
        assert f'"{flag}"' in out
    assert "eos_token_id=-1 if args.ignore_eos" in out
    assert '"kernel_source": "compile"' in out


def test_legacy_demo_can_route_decode_through_the_extend_kernel():
    out = patch_demo.patch_source(LEGACY_FIXTURE)
    assert '"--decode-via-extend"' in out
    assert "if spec_decode_config or args.decode_via_extend:" in out


def test_legacy_demo_ablation_flags_set_their_defines_before_compile():
    out = patch_demo.patch_source(LEGACY_FIXTURE)
    for flag, define in (("--spec-never-accept", "MKP_SPEC_NEVER_ACCEPT"),
                         ("--extend-as-decode", "MKP_EXTEND_AS_DECODE"),
                         ("--norm-linear-no-tail", "MKP_NORM_LINEAR_NO_TAIL"),
                         ("--argmax-lowest-index", "MKP_ARGMAX_LOWEST_INDEX")):
        assert f'"{flag}"' in out
        assert out.index(define) < out.index("mpk.compile(")
    assert '" -D" + d' in out


def test_legacy_patch_fails_loudly_when_an_anchor_moves():
    with pytest.raises(patch_demo.PatchError):
        patch_demo.patch_source(LEGACY_FIXTURE.replace("eos_token_id=model.config.eos_token_id,", "eos=None,"))
