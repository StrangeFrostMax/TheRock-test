# What is pending, and what would settle it

Two lists that were spread across nine pages, in one place.

The first is **every check that skips in this environment**, with the reason each one skips and the
way to make it run. "Skipped" is not "passed": a check that skips because there is no GPU in the
authoring sandbox is evidence of nothing, and the register says which ones those are.

The second is **every conditional next step the pages state** — the "if the measurement comes back
X, then do Y" items under headings like *What would make this page change*. Each is a decision
waiting on a number, and the number is named in the page rather than promised here.

Both are extracted, not retyped: `tools/pending.py` reads the skip calls out of `tests/` and the
numbered items out of `docs/`, so a new skip or a new item appears in the register by itself, and
`--check` fails if the record has drifted from the tree. Where a page is the source, the register
repeats the page's own headline rather than paraphrasing the argument.

## Running the pending checks

The two external trees are the only thing standing between this repository and its strongest
evidence, and both are one script away:

```bash
./setup_llvm_subset.sh  /tmp/llvm-subset      # 8 .td files, ~1 MB, at the pinned LLVM commit
python3 tools/isa_inventory.py --tree /tmp/llvm-subset
ROCMLITE_LLVM_TREE=/tmp/llvm-subset python3 -m unittest discover -s tests -t tests

./setup_reference_tree.sh /tmp/rocm-slice     # 12 files, at the pinned rocm-libraries commit
python3 tools/abi_contract.py --tree /tmp/rocm-slice
```

Everything else — the GPU gates, the `hipcc` build, the Windows path — needs hardware this project
does not have, and no amount of restructuring will change that. What can change is whether the
answer is *written down in one place*, which is what this page is for.

## The register

<!-- BEGIN PENDING -->
15 skip sites, 1 optional module (18 tests), 2 external trees, 4 gates, 22 conditional items.

### Skips, and why each one is a skip

| test | file | skips when |
| --- | --- | --- |
| `test_the_tool_runs_and_reports` | `test_abi_contract.py` | no python |
| `test_tree_mode_skips_rather_than_lying` | `test_abi_contract.py` | no rocm-libraries checkout: run setup_reference_tree.sh for the faithful check |
| `test_logic_targets_cover_every_modelled_legacy_arch` | `test_edition_tools.py` | PyYAML not installed |
| `test_tree_mode_passes_when_a_checkout_is_present` | `test_isa_inventory.py` | no llvm checkout: set ROCMLITE_LLVM_TREE to run the faithful check |
| `test_the_schedule_is_race_free_under_thread_sanitizer` | `test_kernel_emul.py` | no ThreadSanitizer available: … |
| `setUp` | `test_numeric.py` | no host C++ compiler (g++) available |
| `test_convolution_is_clean_under_sanitizers` | `test_numeric.py` | compiler does not support -fsanitize=address,undefined |
| `test_attention_survives_every_contraction_setting` | `test_numeric.py` | compiler does not accept -ffp-contract=… |
| `test_attention_is_clean_under_sanitizers` | `test_numeric.py` | compiler does not support -fsanitize=address,undefined |
| `setUp` | `test_plan_mutation.py` | no host C++ compiler (g++) available |
| `test_env_script_is_valid_shell` | `test_sdk.py` | no bash |
| `test_shell_syntax` | `test_sdk.py` | no bash |
| `test_both_cards_are_accepted_and_others_are_refused` | `test_sdk.py` | no bash |
| `setUp` | `test_wave_table.py` | no host C++ compiler (g++) available |

### External trees, and the script that fetches one

| tree | what it unlocks | fetch | then | needs |
| --- | --- | --- | --- | --- |
| `ROCMLITE_LLVM_TREE` | an LLVM checkout, for the ISA inventory's faithful re-read | `setup_llvm_subset.sh` | `python3 tools/isa_inventory.py --tree <dir>` | network, once (8 .td files, ~1 MB) |
| `rocm-libraries checkout` | the pinned rocm-libraries slice, for the ABI contract and the patcher | `setup_reference_tree.sh` | `python3 tools/abi_contract.py --tree <dir>` | network, once (~12 files at the pin) |

### Optional modules

- **PyYAML** (`import yaml`): 18 tests, because the generated library logic is YAML.
  `python3 -m pip install --user pyyaml`

### Gates, and what each one needs

| gate | needs |
| --- | --- |
| `verify/gate0_environment.sh` | ROCm runtime (rocminfo), hipcc |
| `verify/gate1_codeobjects.sh` | nothing beyond a shell |
| `verify/gate2_conv.sh` | ROCm runtime (rocminfo), hipcc |
| `verify/gate2_matmul_epilogue.sh` | ROCm runtime (rocminfo), hipcc |

### Conditional next steps

Each row is a measurement that would settle a decision. The text is the page's own, not a summary of it.

| page | # | what would settle it |
| --- | --- | --- |
| `graphs.md` | 1 | capture succeeds |
| `graphs.md` | 2 | the refusal works |
| `graphs.md` | 3 | replay is faster |
| `graphs.md` | 4 | both widths |
| `isa-inventory.md` | 1 | The SAD family for retrieval and for K-quant scale search. |
| `isa-inventory.md` | 2 | v_perm_b32 for the int4→int8 widening in the mixed dot. |
| `isa-inventory.md` | 3 | The pack-and-convert ops in the quantiser. |
| `isa-inventory.md` | 4 | __builtin_amdgcn_s_memrealtime in a gate. |
| `navi22.md` | 1 | Mixed int4-by-int8: two v_dot4 after widening versus eight multiplies. |
| `navi22.md` | 2 | The int4-activation rung against the int8 one |
| `navi22.md` | 3 | Lane-strided against contiguous blocks |
| `navi22.md` | 4 | Int8 GEMM at rung I8 against the fp16 rung |
| `navi22.md` | 5 | The wave32 tile |
| `navi22.md` | 6 | LDS conflict cost on 32 banks with 32 lanes |
| `navi22.md` | 7 | Infinity Cache |
| `polaris-int.md` | 1 | pi_binary_dot_row versus pi_dot_i8x4 at equal bytes read. |
| `polaris-int.md` | 2 | LDS bandwidth and the cost of a conflict |
| `polaris-int.md` | 3 | Gather/scatter throughput |
| `polaris-int.md` | 4 | Fused dequant+GEMM at rung FMA |
| `polaris-int.md` | 5 | v_sad_u8 distance |
| `polaris-int.md` | 6 | Eight rows per wave against four and sixteen |
| `polaris-int.md` | 7 | The matvec's two weight layouts against each other |
<!-- END PENDING -->

## What this page does not do

It does not order the work. Each page orders its own items, for its own reasons, and the register
keeps that order rather than imposing one — `docs/isa-inventory.md` ranks by what would settle the
most, `docs/navi22.md` by what decides the largest claim, and flattening both into one queue would
throw away the reasoning that produced them.

It also does not predict. A gate that needs a GPU is not "likely to pass"; it is unrun. The
distinction is the whole point of the page's first list.
