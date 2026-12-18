-- The endgame fixtures in the vanilla game: the save the game writes of the run as it is, edits to that save's data,
-- and loading a save the way the game continues a saved run. Loaded into the harness (`sim/oracle/lua/harness.lua`)
-- next to it; the game's own scripts are not changed.

-- The text the game writes to `save.jkr` for the run as it is, before compressing it: `save_run` builds the table and
-- the save thread writes `STR_PACK` of it (`compress_and_save`). The harness keeps the game from saving
-- (`G.F_NO_SAVING`); that is lifted for this one call, and the write the call queues is dropped.
function JM_SAVE_TEXT()
  local no_saving = G.F_NO_SAVING
  G.F_NO_SAVING = false
  save_run()
  G.F_NO_SAVING = no_saving
  G.FILE_HANDLER.run = nil
  G.FILE_HANDLER.update_queued = nil
  return STR_PACK(G.ARGS.save_run)
end

local function sorted_keys(t)
  local keys = {}
  for k in pairs(t) do keys[#keys + 1] = k end
  table.sort(keys)
  return keys
end

-- Edits the data of a save text (`JM_SAVE_TEXT`) into the boss of ante `spec.ante` and returns the edited text and
-- every edit made (`path`, `old`, `new`) as `{text = ..., edits = ...}`. Only values of the save change; no code is
-- added. `spec`: `ante`, `round` (rounds played before the boss), `boss` (the boss blind's key), `hands` and
-- `discards` (per round), `chips` and `mult` (of every poker hand). The real-game replay makes its fixtures with it.
function JM_EDIT(text, spec)
  local save = STR_UNPACK(text)
  local g = save.GAME
  local rr = g.round_resets
  local edits = {}
  local function set(path, t, k, v)
    edits[#edits + 1] = {path = path, old = t[k], new = v}
    t[k] = v
  end
  set('GAME.round_resets.ante', rr, 'ante', spec.ante)
  set('GAME.round_resets.blind_ante', rr, 'blind_ante', spec.ante)
  set('GAME.round', g, 'round', spec.round)
  set('GAME.blind_on_deck', g, 'blind_on_deck', 'Boss')
  set('GAME.round_resets.blind_states.Small', rr.blind_states, 'Small', 'Defeated')
  set('GAME.round_resets.blind_states.Big', rr.blind_states, 'Big', 'Defeated')
  set('GAME.round_resets.blind_states.Boss', rr.blind_states, 'Boss', 'Select')
  set('GAME.round_resets.blind_choices.Boss', rr.blind_choices, 'Boss', spec.boss)
  set('GAME.round_resets.hands', rr, 'hands', spec.hands)
  set('GAME.round_resets.discards', rr, 'discards', spec.discards)
  set('GAME.dollars', g, 'dollars', 0)
  for _, name in ipairs(sorted_keys(g.hands)) do
    set('GAME.hands.' .. name .. '.chips', g.hands[name], 'chips', spec.chips)
    set('GAME.hands.' .. name .. '.mult', g.hands[name], 'mult', spec.mult)
  end
  return {text = STR_PACK(save), edits = edits}
end

-- Loads a save text as the game continues a saved run (`G:start_run({savetext = ...})` on the unpacked save), with
-- the card counters restarted as `H.start` restarts them for a new run, and returns the state once the game waits
-- for input.
function JM_LOAD(text)
  local save = STR_UNPACK(text)
  G:delete_run()
  H.rebase()
  G.sort_id = 0
  G.playing_card = 0
  G:start_run({savetext = save})
  H.settle()
  return H.state()
end
