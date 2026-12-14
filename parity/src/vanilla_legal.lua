-- The vanilla game's legal actions at a settled decision point, as the simulator's action codes (`sim::Action`'s
-- Display), read from the game's own button predicates (`G.FUNCS.can_*`, `G.FUNCS.reroll_boss_button`,
-- `Card:can_use_consumeable`, `Card:can_sell_card`). A predicate is called on a stand-in UI element; a card
-- selection is tried by setting `G.hand.highlighted` for the call and restoring it, so nothing is queued, drawn or
-- played. Two refusals the game makes inside the button's callback rather than its predicate are written out:
-- `G.FUNCS.check_for_buy_space` (buying without room) and `Card:check_use` (Ankh without a free joker slot); both
-- show an alert and change nothing else. The play button's `blind.block_play` is read as cleared: a boss sets it
-- while its debuff text plays (`Blind:alert_debuff`) and clears it once the text is done, without changing anything
-- else; it is an animation lock that the headless harness does not wait out.
--
-- Hand selections are the sets of at most `G.hand.config.highlighted_limit` cards among the first 32 that hold every
-- card the game keeps selected (The Cerulean Bell). Joker and hand moves and sorts are always possible and, as in
-- the simulator, not listed. Loaded into the oracle harness: `JM_LEGAL()` returns the codes as a JSON array.

local MASK_BITS = 32
local S = G.STATES
local PACK = {[S.TAROT_PACK] = true, [S.PLANET_PACK] = true, [S.SPECTRAL_PACK] = true,
              [S.STANDARD_PACK] = true, [S.BUFFOON_PACK] = true}

local function mask_str(m) return string.format('%.0f', m) end

-- A UI element for a predicate to enable or disable.
local function element(ref)
  return {config = {ref_table = ref}, UIBox = {states = {}, alignment = {offset = {}}},
          children = {{children = {{config = {}}}}, {children = {{config = {}}}}}}
end

local function enabled(fn, ref)
  local e = element(ref)
  G.FUNCS[fn](e)
  return e.config.button ~= nil
end

local function hand_cards() return G.hand and G.hand.cards or {} end

-- f() with the hand cards of mask m as the selection.
local function with_selection(m, f)
  local sel = {}
  for i, c in ipairs(hand_cards()) do
    if i <= MASK_BITS and math.floor(m / 2 ^ (i - 1)) % 2 == 1 then sel[#sel+1] = c end
  end
  local saved = G.hand.highlighted
  G.hand.highlighted = sel
  local ok, res = pcall(f)
  G.hand.highlighted = saved
  if not ok then error(res, 0) end
  return res
end

-- The cards every selection holds, nil if one is beyond the first 32 (then no selection is possible).
local function kept_selected()
  local m = 0
  for i, c in ipairs(hand_cards()) do
    if c.ability and c.ability.forced_selection and c.highlighted then
      if i > MASK_BITS then return nil end
      m = m + 2 ^ (i - 1)
    end
  end
  return m
end

local function popcount(m)
  local n = 0
  while m > 0 do n = n + m % 2; m = math.floor(m / 2) end
  return n
end

local function lowbit(m)
  local b = 1
  while math.floor(m / b) % 2 == 0 do b = b * 2 end
  return b
end

-- The selections the hand allows, as masks in increasing order (empty excluded).
local function selections()
  local kept = kept_selected()
  if not kept then return {} end
  local limit = G.hand.config.highlighted_limit or 5
  local n = math.min(#hand_cards(), MASK_BITS)
  local out, m, total = {}, 1, 2 ^ n
  while m < total do
    if popcount(m) > limit then
      m = m + lowbit(m)
    else
      local holds = true
      for i = 0, MASK_BITS - 1 do
        if math.floor(kept / 2 ^ i) % 2 == 1 and math.floor(m / 2 ^ i) % 2 == 0 then holds = false; break end
      end
      if holds then out[#out+1] = m end
      m = m + 1
    end
  end
  return out
end

-- G.FUNCS.check_for_buy_space's condition, without its alert.
local function buy_space(card)
  local neg = (card.edition and card.edition.negative) and 1 or 0
  local set = card.ability.set
  if set == 'Voucher' or set == 'Enhanced' or set == 'Default' then return true end
  if set == 'Joker' and #G.jokers.cards < G.jokers.config.card_limit + neg then return true end
  if card.ability.consumeable and #G.consumeables.cards < G.consumeables.config.card_limit + neg then return true end
  return false
end

-- Card:check_use refuses Ankh without a free joker slot when G.FUNCS.use_card starts, before anything happens to a
-- held or pack card. Buying and using at once passes: G.FUNCS.buy_from_shop takes the card and its price first.
local function refused_on_use(card)
  return card.ability.name == 'Ankh' and #G.jokers.cards >= G.jokers.config.card_limit
end

-- The selection masks with which the consumable `card` can be used (by `predicate`): 0 alone for one that takes no
-- hand cards (the selection does not matter to it), else each selection the predicate accepts.
local function use_masks(card, predicate)
  local out = {}
  local cons = card.ability.consumeable
  local takes_cards = type(cons) == 'table' and ((cons.max_highlighted or 0) > 0) or card.ability.name == 'Aura'
  if not takes_cards then
    if with_selection(0, function() return enabled(predicate, card) end) then out[1] = 0 end
    return out
  end
  for _, m in ipairs(selections()) do
    if with_selection(m, function() return enabled(predicate, card) end) then out[#out+1] = m end
  end
  return out
end

-- use_masks for using a held or pack card, which Card:check_use can refuse.
local function checked_use_masks(card, predicate)
  if refused_on_use(card) then return {} end
  return use_masks(card, predicate)
end

function JM_LEGAL_CODES()
  local out = {__array = true}
  local function add(s) out[#out+1] = s end
  local st = G.STATE
  if st == S.GAME_OVER then return out end
  if st == S.BLIND_SELECT then
    add('select')
    if G.GAME.blind_on_deck == 'Small' or G.GAME.blind_on_deck == 'Big' then add('skip') end
    if enabled('reroll_boss_button', nil) then add('reroll_boss') end
  elseif st == S.SELECTING_HAND then
    for _, m in ipairs(selections()) do
      local ok = with_selection(m, function()
        local blocked = G.GAME.blind.block_play
        G.GAME.blind.block_play = nil
        local r = {enabled('can_play'), enabled('can_discard')}
        G.GAME.blind.block_play = blocked
        return r
      end)
      if ok[1] then add('play ' .. mask_str(m)) end
      if ok[2] then add('discard ' .. mask_str(m)) end
    end
  elseif st == S.SHOP then
    for i, c in ipairs(G.shop_jokers.cards) do
      if enabled('can_buy', c) and buy_space(c) then add('buy ' .. (i - 1)) end
      if c.ability.consumeable then
        for _, m in ipairs(use_masks(c, 'can_buy_and_use')) do add('buy_use ' .. (i - 1) .. ' ' .. mask_str(m)) end
      end
    end
    for i, c in ipairs(G.shop_vouchers.cards) do
      if enabled('can_redeem', c) then add('redeem ' .. (i - 1)) end
    end
    for i, c in ipairs(G.shop_booster.cards) do
      if enabled('can_open', c) then add('open ' .. (i - 1)) end
    end
    if enabled('can_reroll', nil) then add('reroll') end
    add('end_shop')
  elseif PACK[st] then
    for i, c in ipairs(G.pack_cards.cards) do
      if c.ability.consumeable then
        for _, m in ipairs(checked_use_masks(c, 'can_use_consumeable')) do add('pick ' .. (i - 1) .. ' ' .. mask_str(m)) end
      elseif enabled('can_select_card', c) then
        add('pick ' .. (i - 1) .. ' 0')
      end
    end
    if enabled('can_skip_booster', nil) then add('skip_pack') end
  elseif st == S.ROUND_EVAL then
    add('cash_out')
  else
    error('JM_LEGAL: not a decision point (state ' .. tostring(st) .. ')')
  end
  for i, c in ipairs(G.consumeables.cards) do
    for _, m in ipairs(checked_use_masks(c, 'can_use_consumeable')) do add('use ' .. (i - 1) .. ' ' .. mask_str(m)) end
  end
  for i, c in ipairs(G.jokers.cards) do
    if enabled('can_sell_card', c) then add('sell_joker ' .. (i - 1)) end
  end
  for i, c in ipairs(G.consumeables.cards) do
    if enabled('can_sell_card', c) then add('sell_consumable ' .. (i - 1)) end
  end
  return out
end

function JM_LEGAL() return JSON.encode(JM_LEGAL_CODES()) end
