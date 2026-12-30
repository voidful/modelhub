# ALBERT Chinese Small checkpoints

Seven original PyTorch files with a versioned [catalog](models.json).
Use Python 3.8+ to verify a checkout or identify a renamed download.
The checker works offline and reads bytes only.

[Checkpoint checks](check_models.py) · [Tests](tests)

## 中文問答該選哪一個？

中文閱讀理解選 [qa_zhmrc](albert_chinese_small/qa_zhmrc/model.pt)，
英文閱讀理解選 [qa_enmrc](albert_chinese_small/qa_enmrc/model.pt)。
兩者都叫 `model.pt`，都是 **18,979,167 位元組**。請保留各自的資料夾或
改成不同檔名。已經改名也能用 `identify` 查出是哪一份。

```bash
python3 check_models.py list --task qa --language zh
python3 check_models.py verify qa_zhmrc
python3 check_models.py verify --all
```

## Download and verify one model

From this checkout, use the pinned link below to save the Chinese QA
checkpoint under a distinct name. The download needs a network connection.
The two verification commands work with local files only.

```bash
curl -fL "https://raw.githubusercontent.com/voidful/modelhub/9eb9b04390a6b57c97b2fe6cd9c9e3bffb4097f0/albert_chinese_small/qa_zhmrc/model.pt" -o qa_zhmrc.pt
python3 check_models.py verify qa_zhmrc qa_zhmrc.pt
python3 check_models.py identify qa_zhmrc.pt
```

`verify` also accepts a TFkit alias. `identify` matches the entire file by
byte count and SHA-256. A missing file, a pointer, a partial download or
a different model fails verification with a nonzero exit code. For every
download URL and checksum, use `python3 check_models.py list --json`.

| Model ID | Task | Language | TFkit alias | Bytes |
| --- | --- | --- | --- | ---: |
| [qa_zhmrc](albert_chinese_small/qa_zhmrc/model.pt) | Reading comprehension | zh | `tfkit_zh_mrc_small` | 18,979,167 |
| [qa_enmrc](albert_chinese_small/qa_enmrc/model.pt) | Reading comprehension | en | `tfkit_en_mrc_small` | 18,979,167 |
| [clas_lihkgcat](albert_chinese_small/clas_lihkgcat/model.pt) | Classification | zh | `tfkit_zh_lihkg_small` | 19,029,186 |
| [clas_udicstm](albert_chinese_small/clas_udicstm/model.pt) | Classification | zh | `tfkit_zh_stm_small` | 18,979,258 |
| [gen_dream](albert_chinese_small/gen_dream/model.pt) | Generation | zh | `tfkit_zh_dream_small` | 51,513,122 |
| [gen_pttchat](albert_chinese_small/gen_pttchat/model.pt) | Generation | zh | `tfkit_zh_chatptt_small` | 51,513,143 |
| [tag_clner](albert_chinese_small/tag_clner/model.pt) | Sequence tagging | zh | `tfkit_zh_ner_small` | 19,008,892 |

### QA checksums

| ID | SHA-256 |
| --- | --- |
| `qa_zhmrc` | `7a97b0b13de462c29dfb84074220a6b1b90add0309141dffc78fe497c607486a` |
| `qa_enmrc` | `cf21c534746a4c40b36aba755774db2046d15b499958306a447c849cc9c14544` |

The IDs and task prefixes come from the [checkpoint snapshot](https://github.com/voidful/modelhub/tree/9eb9b04390a6b57c97b2fe6cd9c9e3bffb4097f0/albert_chinese_small).
Aliases and the language codes follow the [historical TFkit mapping](https://github.com/voidful/nlp2go/blob/d19cddfc3ca265380a2a9a614f0e6296361b18ec/nlp2go/modelhub.py).
A matching digest establishes byte identity with this catalog. It does not
establish model quality, tokenizer compatibility or the safety of loading
a serialized checkpoint.

Run `python3 -m unittest discover -s tests` from a complete checkout to check
the catalog and failure cases.
