# 可见局面

评测框架在每个决策把可见局面连同网络观测和合法动作交给智能体。[术语表](../GLOSSARY.md)把可见局面定义为由玩家可见信息组成的结构化局面记录。本文是模拟器侧投影 `visible-v2`（`jimbomind.visible`）的字段白名单，并逐项对照术语表中的「玩家可见信息」：玩家在当前决策前能从界面、规则和本局已公开的历史中获知或推导的信息，包括原版界面给出的操作可用状态；未揭示的牌序、未来商店、本局种子和内部随机状态不在此列。

投影的输入是模拟器的局面导出（`Game.state_json()`，格式与原版的 `az_state` 相同）和底层引擎的合法动作。框架从封装层取一份局面副本（分叉的 `BalatroCoreEnv.game()`）生成投影，输出只含下表列出的字段。智能体收到的是紧凑、按键名排序的 JSON（`visible.encode`），不变性检验也逐字节比较这份 JSON。白名单以外的导出字段一律不输出。

## 字段

依据一栏对应术语表的四个来源：**界面**（当前画面上看得到）、**规则**（牌组、赌注和已兑换优惠券决定的规则参数）、**历史**（本局已公开的历史）、**操作**（原版界面给出的操作可用状态）。

| 字段 | 内容 | 依据 |
| --- | --- | --- |
| `format` | 投影版本 `visible-v2` | — |
| `back`、`stake`、`win_ante`、`modifiers`、`starting_params`、`starting_deck_size` | 牌组、赌注及其规则参数 | 规则 |
| `state` | 当前画面（选盲注、出牌、商店、各类卡包等） | 界面 |
| `ante`、`round`、`dollars`、`interest_cap`、`interest_amount`、`bankrupt_at`、`rental_rate`、`perishable_rounds`、`ecto_minus`、`probabilities` | 底注、回合、金钱及利息、透支上限、租赁与易腐规则、外质减手牌、概率倍数 | 界面、规则 |
| `skips`、`hands_played`、`unused_discards` | 本局跳过盲注数、出牌数、未用弃牌数 | 历史 |
| `blind` | 当前盲注：名称、目标分数、倍率、奖金、Boss 效果状态（禁用、已出牌型、限定牌型、手数与弃牌数修正）。决策间的选牌警告在下一次出牌前重置，可见局面中 `blind.triggered` 固定为 `false`，不影响结算时的盲注触发和标签状态。 | 界面 |
| `blind_states`、`blind_choices`、`blind_tags`、`boss_rerolled`、`blind_selected`、`blind_on_deck`、`facing_blind`、`last_blind_boss` | 本底注三个盲注的状态、本底注的 Boss、跳过奖励标签、是否重掷过 Boss | 界面 |
| `bosses_used` | 本局出现过的各 Boss 次数 | 历史 |
| `chips`、`hands_left`、`discards_left`、`hands_played_round`、`discards_used`、`round_dollars`、`rr_hands`、`rr_discards`、`temp_handsize`、`round_bonus`、`most_played` | 本回合得分、剩余手数与弃牌数、回合结算金额、每回合基础手数与弃牌数、临时手牌上限、下回合加成、最常打出的牌型 | 界面、历史 |
| `hands` | 各牌型的等级、筹码、倍率、打出次数、是否已解锁显示 | 界面 |
| `used_vouchers`、`planets_used`、`consumeable_usage_total`、`gros_michel_extinct`、`last_tarot_planet`、`last_hand_played`、`locked`、`tags_locked` | 已兑换的优惠券、用过的星球牌、各类消耗牌使用次数、大麦克香蕉是否已灭绝、最后一张塔罗或星球牌、上一手牌型、解锁档案 | 历史、规则 |
| `hand_limit`、`hand_real_limit`、`joker_limit`、`joker_real_limit`、`consumable_limit`、`consumable_real_limit`、`sort_mode` | 手牌、小丑、消耗牌槽位上限，手牌排序方式 | 界面 |
| `pack_interrupt`、`pack_size`、`pack_choices` | 打开的卡包从哪个画面打开、卡包张数、剩余可选张数 | 界面 |
| `shop_open`、`shop_free`、`shop_d6ed`、`reroll_cost`、`reroll_cost_increase`、`free_rerolls`、`rr_reroll_cost`、`temp_reroll_cost`、`shop_joker_max`、`discount_percent`、`edition_rate`、`joker_rate`、`tarot_rate`、`planet_rate`、`spectral_rate`、`playing_card_rate`、`first_shop_buffoon` | 商店价格、重掷费用与免费次数、商店槽位、各类卡牌出现率、首个商店的小丑包是否已出现 | 界面、规则 |
| `hand` | 手牌，按位置排列。面朝下的牌只给 `{"facing": "back"}` 和是否被选中 | 界面 |
| `discard` | 本回合弃牌堆中玩家见过的牌，按规范顺序排列（原版不显示弃牌堆的顺序）。面朝下弃掉的牌在暗牌 Boss 被禁用后也算见过：原版的牌组视图从那时起不再把它们算作剩余，玩家能推出它们是哪些牌，但推不出各自是哪次弃掉的 | 历史、界面 |
| `unseen` | 玩家分辨不出的牌：抽牌堆、手牌中面朝下的牌、面朝下进入弃牌堆的牌，合成一个多重集，按规范顺序排列 | 界面（牌组剩余构成） |
| `jokers` | 小丑，按位置排列；面朝下的小丑只给 `{"facing": "back"}` | 界面 |
| `consumables` | 消耗牌 | 界面 |
| `pack_cards` | 打开的卡包里的牌；没有打开的卡包时为 `null` | 界面 |
| `shop_jokers`、`shop_vouchers`、`shop_booster`、`used_packs` | 商店货架、优惠券、卡包及本商店已打开的卡包；只在商店画面或从商店打开的卡包中给出，其余时候为 `null` | 界面 |
| `voucher` | 本底注的优惠券；只在商店展示过之后给出（规则同模拟器的 `voucher_seen`：从本局第一个商店起，到击败 Boss、下一底注优惠券掷出为止），否则为 `null` | 界面、历史 |
| `tags` | 持有的标签及轨道标签对应的牌型 | 界面 |
| `orbital` | 本底注盲注选择画面上轨道标签对应的牌型 | 界面 |
| `idol`、`idol_card`、`mail`、`mail_card`、`ancient`、`castle` | 偶像、邮寄返利、远古小丑、城堡本回合的目标；只在玩家能看到对应小丑（持有、在商店或卡包中）时给出，否则为 `null` | 界面 |
| `available` | 当前允许的操作：底层引擎每个合法动作的动作名，涉及槽位的动作带槽位号（如 `buy 0`、`use 1`），不含选牌组合。底层引擎允许重排（移动小丑或手牌、整理手牌）但不把它们列为合法动作，所以它们不在其中 | 操作 |

每张可见牌只给以下字段：

| 牌的种类 | 字段 |
| --- | --- |
| 所有牌 | `key`、`edition`、`debuff`、`base_cost`、`extra_cost`、`cost`、`sell_cost`、`couponed` |
| 扑克牌另加 | `card`、`rank`、`suit`（石头牌不给）、`seal`、`perma_bonus`、`forced_selection`、`played_this_ante`；手牌另加 `highlighted` |
| 小丑另加 | `mult`、`x_mult`、`extra_value`、`eternal`、`rental`、`extra`、`invis_rounds`、`yorick_discards`、`caino_xmult`、`loyalty_remaining`、`to_do_poker_hand`、`steel_tally`、`stone_tally`、`driver_tally`、`nine_tally`、`perishable`、`perish_tally`，即小丑牌面与说明上显示的数值 |
| 消耗牌、优惠券、卡包另加 | `extra_value`、`booster_pos` |

## 不输出的内容

| 导出字段 | 不输出的原因 |
| --- | --- |
| `rng`（含种子和各随机流状态） | 本局种子、内部随机状态 |
| `deck` 的顺序；面朝下的牌是哪一张；弃牌堆的顺序 | 未揭示的牌序（构成以 `unseen` 和 `discard` 多重集给出） |
| 石头牌的 `card`、`rank`、`suit` | 石头牌不显示点数和花色；大理石小丑生成的石头牌点数花色随机，玩家从未见过 |
| 商店画面以外的 `shop_*`、`used_packs`；展示前的 `voucher` | 未来商店 |
| 对应小丑不可见时的 `idol`、`mail`、`ancient`、`castle` 等；`orbital_choices` 中未显示的项 | 界面上看不到的本回合目标 |
| `sort_id`、各张牌的 `sort_id`、`hands_played_at_create`、`times_played`、`suit_nominal_original`、`added_to_deck`、`queue_negative_removal`、`wheel_flipped` | 内部计数与标记，其中卡牌创建计数会泄露未展示的生成次数 |
| `joker_buffer`、`consumeable_buffer`、`dollar_buffer`、`won`、`win_notified`、`used_jokers`、`challenge`、`vouchers_in_shop`、`boosters_in_shop` | 结算过程中的临时量、终局标志，或可能含未展示内容的集合；常量字段 |

## 检验

- 投影的单元测试在模拟器对局上核对：种子和随机状态不出现，面朝下的牌只占位，`unseen` 的张数等于抽牌堆加面朝下的牌，优惠券在商店展示前不给出，商店内容只在商店给出，各小丑的本回合目标只在该小丑可见时给出；石头牌换一个点数花色、弃牌堆换一个顺序，投影逐字节不变。
- [隐藏信息不变性检验](evaluation.md#隐藏信息不变性检验)用 `resample_hidden` 重抽隐藏部分，要求可见局面逐字节不变。它只能发现被重抽的隐藏项，覆盖不到投影漏放的其他字段；那部分靠上面的白名单审查。

## 搜索用骨架局面（解码器）

智能体做搜索时，把一个决策解码成只含可见内容的骨架局面，用自己的随机数补齐隐藏部分，再在封装层上推演（`jimbomind.skeleton`）。解码器在智能体进程里运行，只读智能体本来就收到的输入和它自己的对局历史，从不复制环境的局面。

- `skeleton.decode(state, obs, rng=..., face_down_jokers=..., sold=...)`：由可见局面和这个决策的网络观测写出骨架的局面导出（`Game.state_json()` 的形状）；`skeleton.skeleton(...)` 把它读进 `antezero_sim.Game`。`rng` 是智能体的随机数，在可见证据定不下来时抽取面朝下的槽位里是哪张小丑（见下表）。
- `skeleton.fill(game, state["available"], rng)`：用智能体的随机数抽出种子，经 `Game.resample_hidden` 重抽骨架的隐藏部分，返回补齐后的副本。改变了可见局面 `available`（当前允许的操作）的抽法丢弃重抽，与不变性检验相同；例如面朝下的永恒小丑只能落在不能出售的槽位。`skeleton.draw` 是其中的一次抽取（不合要求时返回 `None`），推理辅助逐次调用它，每次抽取计一次模拟器调用。
- `SimEnv.reset_game(game, rows, jokers_reordered=...)` 在补齐后的局面上开一个封装层环境，`SimEnv.clone()` 复制它，每条推演线各用一份。

忠诚卡在计分时刷新倒计时，随后本局已出手数才增加。小丑停用时还可能漏掉刷新。商店和卡包里新生成的忠诚卡用当前已出手数作为创建时的手数；本局尚未出牌时这个数一定是零。已经出过牌且持有忠诚卡时，现有历史没有记录它的创建时点，解码器抛出 `DecodeError`，不从倒计时猜测倍率。按记忆还原的暗小丑也遵守这条规则。通用推理辅助此时保留纯模型动作，已经执行的前向和解码照常计费。

卖掉面朝下的小丑后，如果售价仍不能排除忠诚卡留在手中，解码器同样拒绝推演。例如忠诚卡与旗帜都能卖 2 元，卖出其中一张所得的 2 元不能说明卖掉的是哪一张。

除可见局面外，解码器用到的内容及其依据：

| 内容 | 取自 | 依据 |
| --- | --- | --- |
| 每张扑克牌的打出次数 | 网络观测的牌行（手牌、抽牌堆视图、商店、卡包各行的第 19 列）。未见的牌与抽牌堆视图的牌行按打出次数以外的各列（牌的样子）一一对上；样子相同的牌之间怎么对应，编码出的观测都一样 | 历史：本局打出过哪些牌；界面：牌组视图列出剩余的牌。弃牌堆的牌在观测里没有牌行，骨架记为 0；未见的牌比抽牌堆视图的牌行多时，多出的记为 0 |
| 抽牌堆的张数 | 网络观测的标量第 28 项 | 界面：牌组上显示的剩余张数。它与面朝下的手牌数、面朝下弃掉的张数之和须等于可见局面 `unseen` 的张数，否则解码报错 |
| 上一手牌的得分、筹码与倍率，以及当时盲注的目标分 | 网络观测的回合上下文（第 0–3 项是取对数后的值，反算后再写出同样的值） | 界面：出牌后显示的得分、筹码与倍率 |
| 面朝下进入弃牌堆的张数 | 网络观测的弃牌堆总张数减去可见局面 `discard` 的张数 | 界面：弃牌堆的张数 |
| 面朝下的小丑是哪些 | 智能体的历史：翻面之前最后一次全部朝上时看到的小丑，作为多重集 | 历史：琥珀橡果翻面并洗乱之前，玩家见过自己的小丑。各小丑落在哪个槽位由 `fill` 用智能体的随机数决定，只受 `available` 中能否出售的约束；一张小丑都不能出售时（全是永恒小丑，或此时不许出售），记住的小丑按各自原样放入槽位。记不住的槽位放一张普通小丑，不能出售的槽位上它是永恒的 |
| 翻面后卖掉的小丑是哪些 | 智能体的历史：卖掉一张面朝下的小丑时，前后两个可见局面的金钱之差 | 界面：出售所得的金钱。记住的小丑比面朝下的槽位多时，卖掉的那张从售价等于这笔钱的候选中、用智能体的随机数抽取（没有售价相符的，就从可出售的候选中抽；永恒小丑不能出售）；剩下的小丑也按能否出售分到槽位。售价相同的几张之间，剩下的是哪张由随机数定，不由记忆顺序决定 |
| 上一步是否重排了小丑 | 智能体的历史：它自己选的上一个动作 | 自己的操作：一个决策只能重排一次 |

这些历史放在智能体进程里的 `skeleton.History`，每局一份，在该局的 BEGIN 时新建：`saw(state)` 记下每个决策收到的可见局面，`acted(action)` 记下自己选的动作。它不接收可见局面、网络观测和自己的动作以外的任何输入。[辅助智能体](inference.md#历史与随机数)按这一方式保存历史和随机数。

可见局面和网络观测都不给出的内容，骨架用不带信息的占位：随机流（固定种子的新局）、抽牌堆顺序、没见过的牌中哪些在抽牌堆、哪些面朝下在手牌或弃牌堆、商店展示前的本底注优惠券（`v_overstock_norm`）、无人看见的小丑本回合目标（固定种子新局的值）、石头牌的点数与花色（黑桃 A）、牌的创建编号、`added_to_deck`（持有的小丑与消耗牌为真，其余为假）、`suit_nominal_original`（与当前花色相同）、`used_jokers`（眼下看得见的卡）。`fill` 重抽随机流、抽牌堆顺序、面朝下的牌、面朝下小丑的位置和未展示的优惠券，这些占位不会进入推演；其余几项只在推演往后时可能与真实对局不同（例如之后的商店与卡包不避开见过的卡、石头牌被吸血鬼去掉增强后的点数花色），不影响当前决策的观测与合法动作。

[解码往返检验](evaluation.md#解码往返检验)在开发面板的决策点上检验：解码并补齐后重新编码，网络观测、合法动作和可见局面都与真实局面完全相同。
