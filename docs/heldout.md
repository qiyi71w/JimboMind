# 留出批与正式评测前提

`jimbomind heldout` 管理正式评测用的留出批：生成、承诺、一次机会登记、两阶段消耗前检查、揭示与核对。术语以[术语表](../GLOSSARY.md)为准；开局、开发面板与评测运行见[评测](evaluation.md)。

留出批一经使用就不能撤回，唯一的补救是换一批新的。所以每一步都先核对前提，不满足就拒绝，并说明缺了什么。

## 生命周期

```mermaid
stateDiagram-v2
  [*] --> generated: heldout new
  generated --> committed: heldout commit（之后在公开仓库发布，heldout publish 记录）
  committed --> consumed: heldout consume（第一阶段检查通过后，首次使用真实开局）
  consumed --> revealed: heldout reveal（评测有了结果或已作废）
  revealed --> demoted: heldout demote
```

每次状态变化都在批次记录的 `history` 中写下时间和证据（位置与 SHA-256）。

## 私有存放

留出批放在一个私有的存放目录（`--store`）里，不放进任何 Git 工作树：目录或它的上级是 Git 工作树时，命令一律拒绝。写出的文件只有属主可读。

| 文件 | 内容 | 公开 |
| --- | --- | --- |
| `batches/<NNN>/batch.json` | 批次记录：批序号、批大小、声明类型、各智能体的 冻结智能体身份与产物哈希、冻结的动作上限、状态与历史、发布记录、场地、各次消耗前检查 | 否 |
| `batches/<NNN>/salt` | 盐值（十六进制） | 揭示时 |
| `batches/<NNN>/openings.json` | 开局清单 | 揭示时 |
| `batches/<NNN>/commitment.json` | 承诺，原样发布 | 是 |
| `batches/<NNN>/reveal.json` | 揭示内容：盐值，清单与承诺的哈希 | 是 |
| `batches/<NNN>/verification.json` | 揭示时的核对结果，含本机运行目录路径；第三方用 `heldout verify` 自行核对 | 否 |
| `batches/<NNN>/preflight/phase<1\|2>-<NNN>.json` | 每次消耗前检查的完整结果 | 随复核材料 |
| `register.json` | 一次机会登记 | 否 |
| `agents.json` | 各冻结智能体的正式动作上限 | 否 |

揭示之前，盐值和开局清单只在这里，以及跑这批评测所需的副本中。评测进程隔离的边界见[进程隔离](evaluation.md#进程隔离)：智能体进程与评测框架属于同一用户，存放目录与评测在同一台机器上时，智能体进程在技术上读得到它。

## 生成

`heldout new` 生成下一批：

- 批大小每副 1,000 局（共 15,000 局）。每副 650 局须在生成时给出开发者的批准（`--size-approval`），没有批准就拒绝；其他大小一律拒绝。批大小写进承诺，之后不能改。
- 种子：生成新的 32 字节随机盐值。第 i 个候选是 `HMAC-SHA256(盐值, "jimbomind/heldout-v1/<批序号>/<i>")` 按开发面板的规则（逐字节拒绝采样）取出的 8 个原版种子字符。候选在保留桶内、不是人类起始池录像的种子、不在开发面板 v1 中、批内未出现过，才被接受；第 k 个被接受的种子分给第 `k mod 15` 副牌组。所以只凭盐值、批序号和批大小就能重新生成整份清单。
- 与以往各批不相交：新批的种子与存放目录中已有各批（不论状态）的种子有重叠时，换一个盐值重新生成。
- 清单就是面板格式，面板名为 `heldout-v1-<批序号>`，可直接交给 `jimbomind eval --panel`。

每批绑定要评测的声明类型，以及在这批开局上对局的冻结智能体：

| 声明类型 | 判定（见正式评测） | 针对的智能体 |
| --- | --- | --- |
| `above-best-public` | 主成绩 95% 下界 > 35.3% | 被评智能体 |
| `reach-50` | 主成绩 95% 下界 ≥ 50% | 被评智能体 |
| `better-than-previous` | 新旧智能体在同一批上的配对差下界 > 0 | 被评智能体；同时记录上一个智能体 |
| `pure-model-above-best-public` | 纯模型胜率按同一规则过线 | 同一网络关闭全部辅助的纯模型 |

- 每个智能体要给出它在开发面板 v1 上完整、按标准设置跑完的运行目录（`--dev-run`、`--previous-dev-run`、`--pure-model-dev-run`），冻结智能体身份取自其中 `run.json` 的 `agent`：智能体进程报告的网络权重哈希、模型配置、推理配置（启用的推理辅助与分配方式及其参数）、声明的单局预算和换算系数。其中任一项变化，就是另一个冻结智能体。产物哈希是冻结智能体身份按键排序、无空格写成 JSON 后的 SHA-256。
- 身份还绑定实现指纹：对智能体、协议、计费、推理配置、搜索、解码和可见局面模块，以及 AnteZero 智能体包的 Python 源码，分别按文件名和内容计算摘要。安装位置不参与。早期没有指纹的开发读数须先重跑，不能续写旧运行或沿用旧检查结果。
- `--pure-model-dev-run` 也可单独用于同批测量。纯模型已有有效声明结果时，仍提供该运行，但不再申请 `pure-model-above-best-public`，只报告这次的纯模型胜率。一次机会按申请的声明登记。
- `better-than-previous` 的上一个智能体，必须是最近一个有有效正式结果（过线或有效未过线）的被评智能体。
- 正式动作上限 = 该智能体开发面板运行中最长一局动作数的 3 倍，在它的第一批生成时冻结，之后各批沿用，不再重算。开发面板上超出 3,000 步上限的局按 3,000 计，数量记在 `agents.json` 中。

## 承诺

`heldout commit` 写出 `commitment.json`，状态变为 committed。承诺只含哈希与数字，不含种子、盐值或本机路径：

| 字段 | 内容 |
| --- | --- |
| `batch`、`panel`、`generator` | 批序号、面板名、生成规则版本 `heldout-v1` |
| `per_deck`、`openings` | 批大小 |
| `claims` | 声明类型 |
| `salt_sha256` | 盐值的 SHA-256 |
| `manifest_sha256` | 开局清单文件的 SHA-256 |
| `agents` | 各角色智能体的产物哈希 |
| `action_limits` | 各角色冻结的正式动作上限 |
| `action_layers` | 各角色开发读数的动作层，含 `reorder_mask`；两种检验证据、运行与逐局记录均须一致 |

承诺以本项目公开仓库（`https://github.com/qiyi71w/JimboMind`）中带时间戳的提交发布，发布前由开发者确认全文。发布后用 `heldout publish --repo <本地克隆> --commit <提交> --path <仓库内路径>` 记录：命令核对该提交里这个文件与 `commitment.json` 逐字节相同，且提交已在本项目公开仓库的某个远端跟踪分支上（已推送并取回），再记下仓库、分支、提交和提交时间。远端地址只用来比对，不写入记录也不输出，其中的凭据因此不会落盘。

## 消耗前检查

两个阶段，结果都按批保存在 `preflight/` 下，以最近一次为准。任一项不满足，该阶段不通过，后续操作被拒绝。

### 第一阶段

与场地无关，在首次使用真实留出开局之前完成（`heldout preflight --phase 1`），只能在批次处于 committed 时运行；消耗之后不能再跑。批次每个角色的智能体都要满足：

| 项 | 要求 |
| --- | --- |
| `budget` | 冻结智能体身份声明了单局预算，换算系数是冻结的 `conversion-v1`。评测框架按声明的预算为每局开账、拒绝超出预算的用量 |
| `action_limit` | 正式动作上限已冻结，且与批次记录一致 |
| `endgame_fixtures` | 读夹具运行目录（`--fixtures-run`，即 `fixtures-run` 的输出目录，随后在带模组客户端上重放并跑过 `client-report`）。终局夹具报告（`fixtures-report.json`）为 `endgame-fixtures-v1`、4 个夹具三层通过；跑夹具的对拍工具与现在所用工具（`jimbomind-parity version` 的输出）的可执行文件哈希相同，游戏文件（`lua51.dll` 与脚本树）哈希相同；当前判定器版本是夹具检验过的 `judge-v1`；同一目录里的客户端比对报告（`client-report.json`）表明 4 个夹具全部完整重放、两侧判定一致、夹具检查无失败，报告记下的客户端是钉定的整套（Lovely 0.9.0，Steamodded 1.0.0~BETA-1503a 及其安装目录哈希，BalatroBot 1.5.2 的安装目录哈希与 Python 包版本）；客户端重放的是这次夹具运行：重放的夹具文件哈希与夹具报告相同，且按修改时间，各局原版轨迹不晚于该局客户端轨迹，夹具报告与各局客户端轨迹都不晚于客户端比对报告。在原目录重跑夹具会改写原版轨迹和报告，而客户端重放会跳过已完整重放的局，之前的重放因此不再算数：重跑夹具要写到新的运行目录，再在客户端上重放该目录、生成比对报告。复制运行目录时保留文件修改时间；开发者手打夹具的记录（`--manual-confirmation`，格式见下）确认的 4 个存档就是这次夹具运行的 4 个存档（SHA-256 相同），手打时的游戏文件与这次运行相同，判定器版本与现在相同 |
| `invariance` | 该智能体的隐藏信息不变性检验结果（`invariance-v1`）：用这批的检查盐运行，通过、零差异、五类局面都有，至少 300 个决策点、每点 4 次扰动，投影版本为当前的 `visible-v2`，按声明预算运行 |
| `decode_roundtrip` | 该智能体的[解码往返检验](evaluation.md#解码往返检验)结果（`roundtrip-v1`，带 `--checkpoint` 运行）：用这批的检查盐运行，通过、零差异、五类局面都有，至少 300 个决策点，投影版本为当前的 `visible-v2`，解码器版本为当前的 `skeleton-v2` |
| `commitment_published` | 已记录发布，发布的内容就是这批的承诺 |

不变性检验与解码往返检验的结果按其中的 `agent`（冻结智能体身份）对应到智能体，并且必须为这一批重做：结果中的 `salt` 须等于这批的检查盐（`heldout status --batch N` 的 `check_salt`，由批次盐值派生，批次生成之前无从得知），例如 `jimbomind invariance --salt <check_salt> ...`、`jimbomind roundtrip --checkpoint CKPT --salt <check_salt> ...`。

手打记录是一个 JSON 对象，额外的键（如截图所在位置）只作说明，不参与核对：

| 字段 | 内容 |
| --- | --- |
| `format` | `manual-fixtures-v1` |
| `saves` | 手打的 4 个存档：以夹具文件名为键，文件的 SHA-256 为值，例如 `{"lose.jkr": "<SHA-256>", ...}`。核对只看这 4 个哈希，与夹具报告各夹具的 `sha256` 相同 |
| `vanilla` | 手打所用的游戏文件，与夹具报告的 `tool.vanilla` 同形：`lua51_sha256`、`scripts_sha256` |
| `judge` | 手打对照的判定器版本，如 `judge-v1` |

`endgame_fixtures` 不通过时，报错说明要重做什么：

- 对拍工具换了版本：重跑夹具。重跑出的 4 个存档与手打过的逐字节相同，手打仍然有效；存档变了，要手打这次运行的 4 个存档，再写新的手打记录。
- 游戏文件或判定器版本变了：重跑夹具并重新手打。
- 客户端不是钉定的模组：重跑夹具，在新的运行目录上用钉定的客户端重放，手打不受影响。

### 第二阶段

在逐局配对把关之后、整批运行之前完成（`heldout preflight --phase 2`），批次须已消耗：

| 项 | 要求 |
| --- | --- |
| `phase_1` | 第一阶段最近一次通过 |
| `gate` | 把关结果在这批开局上（面板名与清单哈希）、由被评智能体对局，并且通过 |
| `material_deviation` | 场地为模拟器时：把关未发现实质偏差；准入对拍（`--admission-run`）已通过，其分叉提交和 wheel SHA-256 与运行版本相同；把关和第一阶段的不变性、解码往返证据也必须来自同一版本。场地为原版时不要求此项 |

把关结果文件须是一个 JSON 对象，至少含 `passed`（布尔）、`panel`（`{"name", "sha256"}`）、`agent`（冻结智能体身份）和 `material_deviations`（未解决的实质偏差列表）。第二阶段同时记下场地（`--venue simulator|vanilla`）。

模拟器场地的把关结果还须含完整的 `simulator_version`。`--sim-wheel` 须是已安装且[获准用于正式成绩的归档构建](install.md#更新)；第一阶段通过时所用的不变性和解码往返证据文件须保留原样，以便核对其 `run_version`。

## 一次机会登记

一次机会按「冻结智能体 × 声明类型」登记，键是（产物哈希，声明类型）。

| 结果 | 含义 |
| --- | --- |
| `not_triggered` | 未触发：还没有绑定任何一批 |
| `in_progress` | 进行中，包括中断后尚未续跑的评测 |
| `void_pending_retest` | 作废待重测 |
| `valid_not_passed` | 有效未过线 |
| `passed` | 过线 |

- 首次消耗（`heldout consume`）要求第一阶段通过，并把这批的每个键绑定到它。某个键已在别的批上进行中、中断或有了有效结果时，拒绝消耗。
- 进行中或中断的评测只能在原批上续跑：对已消耗、各键仍在进行中的批再执行 `consume`，即为续跑。
- 作废（`heldout void --reason ... --evidence ...`）针对这批的整次评测，把这批的每个键都记为作废待重测；在出结果之后、揭示或降为开发面板之后发现作废理由，同样可以作废。已作废的评测不能再作废。理由限于三种：`vanilla-gate-failed`（原版把关未通过）、`invariance-difference`（不变性检验出现差异）、`material-deviation`（模拟器上测主成绩时发现实质偏差）。第二阶段记下的场地是原版时，`material-deviation` 不构成作废理由。
- 作废的键只有带上修复证据（`--fix-evidence`）才能消耗新的一批。
- 有效结果（`heldout result --outcome passed|not-passed --evidence ...`）要求第二阶段通过；有效结果不换批，同一键不能再消耗新批，除非这次评测因上述理由作废。

## 揭示与核对

在这批上用模拟器跑的评测须使用这批的开局清单、派生的评测盐和冻结的动作上限：

```bash
jimbomind heldout status --store STORE --batch N   # manifest、evaluation_salt 与 check_salt（私有）
jimbomind eval --panel <manifest> --salt <evaluation_salt> --action-limit <冻结的上限> ...
```

评测盐由批次盐值派生：`HMAC-SHA256(盐值, "jimbomind/heldout-v1/eval")` 的十六进制摘要的前 32 个字符。智能体的随机数种子和对局顺序因此也由承诺固定。

`heldout reveal` 在这批没有进行中的键时执行（评测已有结果或已作废）：先确认存放中的 `commitment.json` 就是已记录发布的那一份，再核对承诺，通过后写出 `reveal.json`（盐值、清单与承诺的哈希）和 `verification.json`，状态变为 revealed。`heldout demote` 把揭示后的批降为开发面板，清单此后按普通面板使用。

任何人拿到承诺、盐值和清单，都能用 `heldout verify` 独立核对，无需存放目录：

- 盐值的 SHA-256 等于承诺中的 `salt_sha256`；
- 清单文件的 SHA-256 等于承诺中的 `manifest_sha256`；
- 按上面的生成规则，用盐值重新生成的清单与揭示的清单逐字节相同；
- 每个给出的模拟器运行目录（`--run`）：`run.json` 中的面板名与清单哈希就是承诺的这一份，每条记录的开局都在清单中；每条记录的牌组、种子和序号与清单中该开局一致，智能体与评测设置与 `run.json` 相同，智能体种子由运行的评测盐和该开局序号算出；评测盐是由盐值派生的那一个；智能体的产物哈希在承诺中；动作上限等于承诺中该角色的冻结值。

原版场地的运行目录格式不同，不在 `verify` 的核对范围内。

## 命令

```bash
jimbomind heldout new --store STORE --claim CLAIM [--claim CLAIM ...] --dev-run RUN \
  [--previous-dev-run RUN] [--pure-model-dev-run RUN] [--per-deck 1000|650 --size-approval TEXT]
jimbomind heldout commit --store STORE --batch N
jimbomind heldout publish --store STORE --batch N --repo CLONE --commit SHA --path FILE
jimbomind heldout preflight --store STORE --batch N --phase 1 --invariance FILE ... --roundtrip FILE ... \
  --fixtures-run DIR --parity-identity FILE --manual-confirmation FILE
jimbomind heldout preflight --store STORE --batch N --phase 2 --gate FILE --venue simulator|vanilla \
  [--admission-run DIR --sim-wheel WHEEL]
jimbomind heldout consume --store STORE --batch N [--fix-evidence FILE ...]
jimbomind heldout result --store STORE --batch N --claim CLAIM --outcome passed|not-passed --evidence FILE ...
jimbomind heldout void --store STORE --batch N --reason REASON --evidence FILE ...
jimbomind heldout reveal --store STORE --batch N [--run DIR ...]
jimbomind heldout demote --store STORE --batch N
jimbomind heldout status --store STORE [--batch N]
jimbomind heldout verify --commitment FILE --salt HEX --manifest FILE [--run DIR ...]
```

- `preflight` 某一阶段不通过时退出码为 1，`verify` 核对不通过时退出码为 1；被拒绝的操作以 `refused:` 开头报错，退出码为 1。
- `--manual-confirmation` 是开发者手打夹具的记录，格式见[第一阶段](#第一阶段)。
- 证据参数（`--evidence`、`--fix-evidence`）记为位置与 SHA-256；目录按其中各文件的相对路径与哈希整体计算。
