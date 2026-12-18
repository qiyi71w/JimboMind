"""External starting points and decision inputs of the pinned AnteZero fork.

Commit IDs identify Git objects; file SHA-256 values identify bytes in that
source snapshot. Run-specific hashes (such as the installed wheel or model)
are recorded separately. A material can be reusable without being regenerable.
"""

from . import visible

_FORK = "87d4e9eba272127c11b2db6f1b9263d88450d36d"
_UPSTREAM = "4475dadcdebca50653143f1a6d8185f82c69ddc3"
_REPO = "https://github.com/qiyi71w/antezero"
_LICENSE_SHA256 = "f8be94405f5d971dc539174c0b986a1390be4ab9e27e1770bb773bb2dd7b7254"
_ACTION_SOURCE = "sim/src/balatro/action_ids.rs"
_LEGAL_SOURCE = "sim/src/balatro/legal.rs"
_WRAPPER_SOURCE = "sim/src/balatro/bal_env.rs"
_MASK_SOURCE = "sim/src/balatro/order_mask.rs"
_OBS_SOURCE = "sim/src/balatro/obs.rs"


def _external(item, paths, regenerable, regeneration, *, sha256=None):
    return {
        "item": item,
        "repository": _REPO,
        "git_commit": _FORK,
        "upstream_repository": "https://github.com/namecallfilter/antezero",
        "upstream_git_commit": _UPSTREAM,
        "paths": paths,
        "sha256": {} if sha256 is None else sha256,
        "license": "MIT",
        "license_scope": "分叉仓库根 LICENSE；未另行核实数据来源或许可。",
        "license_sha256": _LICENSE_SHA256,
        "cost": "未公布",
        "regenerable": regenerable,
        "regeneration": regeneration,
    }


def _external_starting_points(reorder_mask: bool) -> list[dict]:
    baseline = "agent/configs/baseline_1024x64.yaml"
    embedding_256 = "agent/data/text_embeddings_256_v2.pt"
    embedding_384 = "agent/data/text_embeddings_384_v2.pt"
    gold_pool = "agent/pools/human_gold_v2_ante6"
    tuning = "agent/configs/README.md"
    entries = [
        _external("simulator", ["sim/", "Cargo.lock"], True,
                  "从定版源码可重编 abi3 wheel，但不保证与归档 wheel 逐字节相同。"),
        _external("agent_and_trainer_code", ["agent/src/antezero_agent/", "agent/pyproject.toml", "uv.lock"], True,
                  "可从定版源码安装，网络结构与上游检查点格式兼容；不表示能重建上游检查点。"),
        _external("baseline_config", [baseline], True,
                  "可用定版 YAML 和其中指定的起始池、嵌入表重跑基线配方；不保证训练权重逐字节一致。",
                  sha256={baseline: "caa4ca6e8906676cb7595358989c3a3311a521a280f7b7d9e80731e0bd07f9f1"}),
        _external("text_embedding_initializers", [embedding_256, embedding_384], False,
                  "可复用提交中的预训练卡牌文本嵌入表；基线 YAML 指定 256 维，384 维供对应模型使用。"
                  "定版源码未提供重生成这些表的配方。",
                  sha256={embedding_256: "c9288ec79219b9ec31e8af4fe9e9fb0e5eddff06e0972b470a2155a89a182b66",
                          embedding_384: "4e8af7dc621e0dc3a9dcf26511776f26fee8ce0a72bda915ef245a3b940302a6"}),
        _external("human_start_pool", [f"{gold_pool}/index.jsonl", f"{gold_pool}/recordings/"], False,
                  "基线使用该金注人类起始池（30 局录像、1,341 个索引项）；定版录像和索引可重放。"
                  "仓库有人类池构建工具，但不能据此重新产生原始人类对局。",
                  sha256={f"{gold_pool}/index.jsonl": "65f17b8f99e0a3aa1036806421ef470ebc4cef1aa5a75ede8325c3a93b45ef61"}),
        _external("author_tuning_history", [tuning, "TODO.md"], False,
                  "可查阅作者的配方选择、对照结果和 W&B 运行名；定版材料不是含全部日志和权重的可重跑档案。",
                  sha256={tuning: "dcb8c6bedf2bab5de01253b5913cfc7b114a1b0fc274ced1f3b47c7bf7ddf248",
                          "TODO.md": "3225655bbafbf31d2100dfdd9c1f0dffa649b014c0528c1fa0ba4e0d4c7b2347"}),
    ]
    if reorder_mask:
        entries.append(_external(
            "reorder_mask", [_MASK_SOURCE, _LEGAL_SOURCE, "sim/tests/reorder_mask.rs"], True,
            "可用定版封装层以 reorder_mask=true 重跑。只排除在下一决策前不影响结果的小丑重排。",
            sha256={_MASK_SOURCE: "10f2351d364bd0d18a3877a5f5493d0380b0d2f3878b18938a0b9a71423b0036",
                    _LEGAL_SOURCE: "08f3851bbbac7f1a7134ffb31ba5ed75d9eec099f292ce8e1aacabba41a01f4f"},
        ))
    return entries


def inventory(reorder_mask: bool) -> dict:
    """Return review material for the pinned action layer and observations."""
    return {
        "external": _external_starting_points(reorder_mask),
        "action_layer": {
            "env": "antezero_sim.BalatroCoreEnv",
            "reorder_mask": reorder_mask,
            "sources": [_ACTION_SOURCE, _LEGAL_SOURCE, _WRAPPER_SOURCE],
            "action_ids": 152,
            "selection_verbs": 32,
            "actions": {
                "blind": "选择、跳过当前盲注，或重掷 Boss；回合通过后领取结算金额。",
                "play": "无指定牌型出牌，或指定 11 种牌型之一（高牌用无指定动作）；按选牌顺序出牌。"
                        "指定牌型的选牌前缀须仍可组成该牌型，组成后可以补牌。",
                "discard": "按所选手牌弃牌，不另指定牌序。",
                "shop": "购买、购买并立即使用无需手牌目标的消耗牌、兑换优惠券、开包、重掷、离店。",
                "pack": "按槽位选卡，必要时指定手牌目标；或跳过剩余选牌。",
                "owned_cards": "按槽位出售小丑或消耗牌、使用消耗牌并在需要时选目标。"
                               "使用或从卡包选 Death 时，选牌顺序指定复制方向。",
                "joker_reorder": "把至多五张选中的小丑按所选顺序移到最前，其余相对顺序不变。"
                                  "至少两张小丑，且每次非重排动作之间只允许重排一次。",
            },
            "selection": "选牌规格给出最少／最多张数和可先选的槽位；每步依前缀计算可选项与能否停止。"
                         "单次最多显式选五张，游戏强制纳入的手牌不由智能体再选。",
            "automatic": ["回合结算时自动领取金额。", "不能跳过或重掷时自动选择该盲注。",
                          "只剩一个不需选牌的可自动执行动作时执行它。"],
            "representation_limits": [
                "不单独表示手牌移动和整理；出牌顺序和 Death 方向由选牌顺序编码。",
                "保留 59 个旧式小丑移动编号以兼容检查点，但它们永远非法；改用一次选序重排。",
                "手牌前 24 位、小丑前 20 位、消耗牌前 10 位；商店商品 8 位、优惠券与待开卡包各 4 位、"
                "包内卡牌 8 位。超出表示容量的强制手牌会先移入可选范围。",
            ],
            "reorder_rule": (
                "开启：仅在保守规则判定小丑顺序不可能影响下一动作到下一决策前的结果时屏蔽重排。"
                if reorder_mask else "关闭：不因小丑顺序不能改变结果而屏蔽重排。"
            ),
        },
        "observation_features": {
            "sources": [_OBS_SOURCE, "sim/src/balatro/ids.rs", "sim/src/balatro/hand_eval.rs"],
            "visible_state": {"format": visible.FORMAT, "fields": "docs/visible-state.md"},
            "obs_hide_face_down": True,
            "obs_width": 8282,
            "groups": {
                "scalars": "画面、牌组与赌注、底注与回合、金钱、已得分与目标分、盲注、剩余手数和弃牌数、"
                           "槽位上限、规则与商店费用、卡包剩余选择、牌数和历史计数；本底注优惠券展示后才给出。",
                "hand_levels": "各牌型的等级、筹码、倍率、打出次数及是否显示。",
                "hand": "所见手牌的牌种、点数／花色、加强与版本、封蜡、减益、可见加成和使用历史。"
                        "暗牌只占位；石头牌不提供隐藏点数和花色。",
                "jokers": "所见小丑的种类、版本、费用、减益、永恒／易腐／租赁、面板加成及动态计数。暗牌只占位。",
                "consumables": "所持消耗牌的种类、费用及卡面属性。",
                "shop": "已展示的商店商品及其费用和卡面属性。",
                "vouchers": "已展示的商店优惠券及其费用和卡面属性。",
                "boosters": "已展示的待开卡包及其费用和卡面属性。",
                "pack": "已开卡包的卡面及属性。",
                "deck": "剩余牌视图：抽牌堆及未辨认的暗牌合成多重集，按可见特征排序，不保留抽牌或弃牌顺序。",
                "tags": "已持有标签及轨道标签对应牌型。",
                "counts": "各区占用数量（包括弃牌堆张数）。",
                "blind_tags": "跳过小盲注与大盲注的奖励标签及本底注 Boss。",
                "stickers": "兼容旧观测布局的训练占位，恒为零。",
                "hand_target": "兼容旧观测布局的训练占位，恒为零。",
                "bounty": "兼容旧观测布局的训练占位，恒为零。",
                "target": "兼容旧观测布局的训练占位，恒为零。",
                "round_ctx": "上一手得分、筹码、倍率与相对目标分的对数值；上一手牌型、本回合已出及被禁牌型、"
                             "各盲注的目标分与奖金、已兑换优惠券。最高单手分数槽仅在对应训练奖励模式下使用。",
            },
            "derived_card_features": [
                "由可见卡面和规则计算计分筹码、脸牌和花色判定、点数类别；"
                "包括原版剩余牌视图可推导的 Pareidolia 和 Smeared Joker 影响。",
                "由可见小丑目标与卡面计算偶像、邮寄返利、远古小丑和城堡的匹配指示。",
            ],
            "selection_obs": {"width": 44, "content": "只填当前盲注仍缺的筹码（第 7 项，零起算），不是出牌预览。"},
            "hand_context": {"width": 32, "content": "可见点数、规则花色位、强选标记、有效槽位、手牌数，"
                                                     "Four Fingers／Shortcut 状态及出牌张数上下限。"},
        },
    }
