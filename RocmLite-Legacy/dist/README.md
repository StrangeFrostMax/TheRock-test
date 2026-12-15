# RocmLite

This directory is a code base produced by `build_rocmlite.sh` in the RocmLite bundle.
It is hipBLASLt's source tree, patched, plus the RocmLite tools and records.

## What is here

| path | what |
| --- | --- |
| `projects/hipblaslt/library/...` | hipBLASLt host library: gfx1031 arch registration, lazy loading, non-WMMA dispatch, generated logic |
| `projects/hipblaslt/tensilelite/...` | TensileLite: `gfx1031` in `SUPPORTED_ISA`/`architectureMap`, dot2 allowlist |
| `rocmlite/` | patcher, logic generator, schema snapshot, capability model, coverage matrix, payload inventory |
| `rocmlite/rocmlite.json` | exactly which files were changed, how many lines, how many logic documents |
| `rocmlite/MANIFEST.final.sha256` | the hash of every file this build produced |
| `payload/projects/hipblas-common/...`, `payload/.../rocblaslt-types.h` | the four pinned headers the descriptor ABI was transcribed from, carried so the record can be checked without a network: `python3 rocmlite/abi_contract.py --tree payload` re-hashes them against `rocmlite/data/rocblaslt-abi.json` and answers `ABI contract: OK` |
| `MANIFEST.bundle.sha256` | the hash of every file in *this* bundle -- including the headers in `rocmlite/compat/` and `rocmlite/runtime/`, which the SDK-tree manifests do not cover. `sha256sum -c MANIFEST.bundle.sha256` from the bundle root checks it |

## Provenance

```json
{
  "edition": "RocmLite",
  "base": {
    "rocm_version": "10.4.0",
    "source": "version.json"
  },
  "payload_files": 12,
  "patch": {
    "path": "rocmlite.patch",
    "bytes": 666989,
    "files": 80
  },
  "changes": [
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/CMakeLists.txt",
      "kind": "modified",
      "added_lines": 12,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_BBS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_BBS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_BBS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_BBS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HHS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HHS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HHS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HHS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HH_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HH_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HH_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HH_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HSS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HSS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HSS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_HSS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_I8S_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_I8S_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_I8S_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_I8S_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_SSS_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_SSS_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_SSS_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/navi22/40CU/Equality/navi22_Cijk_Ailk_Bjlk_SSS_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/r9nano/36CU/Equality/r9nano_Cijk_Ailk_Bjlk_HHS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/r9nano/36CU/Equality/r9nano_Cijk_Ailk_Bjlk_HHS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/r9nano/36CU/Equality/r9nano_Cijk_Ailk_Bjlk_HHS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/r9nano/36CU/Equality/r9nano_Cijk_Ailk_Bjlk_HHS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/r9nano/36CU/Equality/r9nano_Cijk_Ailk_Bjlk_SSS_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/r9nano/36CU/Equality/r9nano_Cijk_Ailk_Bjlk_SSS_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/r9nano/36CU/Equality/r9nano_Cijk_Ailk_Bjlk_SSS_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/r9nano/36CU/Equality/r9nano_Cijk_Ailk_Bjlk_SSS_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HHS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HHS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HHS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HHS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HH_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HH_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HH_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HH_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HSS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HSS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HSS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_HSS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_SSS_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_SSS_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_SSS_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega10/64CU/Equality/vega10_Cijk_Ailk_Bjlk_SSS_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_BBS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_BBS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_BBS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_BBS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HHS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HHS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HHS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HHS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HH_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HH_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HH_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HH_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HSS_HPA_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HSS_HPA_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HSS_HPA_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_HSS_HPA_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_I8S_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_I8S_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_I8S_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_I8S_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_SSS_NN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_SSS_NT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_SSS_TN_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/vega20/60CU/Equality/vega20_Cijk_Ailk_Bjlk_SSS_TT_RocmLite.yaml",
      "kind": "added",
      "added_lines": 330,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/dot_scalar.hpp",
      "kind": "added",
      "added_lines": 104,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/non_wmma_dispatch.cpp",
      "kind": "added",
      "added_lines": 706,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/non_wmma_dispatch.hpp",
      "kind": "added",
      "added_lines": 93,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/non_wmma_fallback.hpp",
      "kind": "added",
      "added_lines": 745,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp",
      "kind": "modified",
      "added_lines": 42,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/tensile_host.cpp",
      "kind": "modified",
      "added_lines": 5,
      "removed_lines": 0
    },
    {
      "path": "projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py",
      "kind": "modified",
      "added_lines": 6,
      "removed_lines": 0
    }
  ],
  "logic_documents": 72,
  "optional_patch_sets": [],
  "targets": [
    "gfx1031",
    "gfx906",
    "gfx900",
    "gfx803"
  ],
  "environment": {
    "compiled": false,
    "ran_on_gpu": false,
    "note": "source transformation only; see rocmlite/README.md"
  }
}
```

The payload was copied from the 10.4.x pin and hashed before patching; the patch was then
applied and every resulting file compared against `MANIFEST.final.sha256`. If you are
reading a tree that passed that check, it is bit-for-bit the tree the bundle describes.

## What this is not

Nothing here has been compiled or executed. This step is a source transformation: no ROCm,
no compiler and no GPU were involved. Correctness of the kernels is gate 1 on real
hardware, and `rocmlite/README.md` explains which claims are measured and which are not.

## Build

```bash
cmake -S projects/hipblaslt -B build -DGPU_TARGETS="gfx1031;gfx906;gfx900;gfx803"
cmake --build build --target install
```

Then, with the environment variable below set, hipBLASLt will use the VALU fallback when
Tensile has no solution for the arch instead of returning `not_implemented`:

```bash
export ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=1   # default OFF: stock behaviour is unchanged
```
