import Std

namespace OcrBench

structure PageMeta where
  pageId : String
  docId : String
  split : String
  deriving DecidableEq, Repr

def UniquePageIds (pages : List PageMeta) : Prop := (pages.map PageMeta.pageId).Nodup

def DocDisjointSplits (pages : List PageMeta) : Prop :=
  ∀ p ∈ pages, ∀ q ∈ pages, p.docId = q.docId → p.split = q.split

def splitDocs (pages : List PageMeta) (s : String) : List String :=
  (pages.filter (·.split == s)).map PageMeta.docId

theorem docDisjoint_implies_no_shared_doc {pages : List PageMeta}
    (h : DocDisjointSplits pages) {s₁ s₂ : String} (hne : s₁ ≠ s₂) :
    ∀ d ∈ splitDocs pages s₁, d ∉ splitDocs pages s₂ := by
  simp only [splitDocs, List.mem_map, List.mem_filter, beq_iff_eq]
  rintro d ⟨p, ⟨hp, rfl⟩, rfl⟩ ⟨q, ⟨hq, rfl⟩, heq⟩
  exact hne (h p hp q hq heq.symm)

theorem unique_key_eq {α β : Type} {key : α → β} {rows : List α}
    (h : (rows.map key).Nodup) {p q : α} (hp : p ∈ rows) (hq : q ∈ rows)
    (heq : key p = key q) : p = q := by
  induction rows with
  | nil => contradiction
  | cons x xs ih =>
    obtain ⟨fresh, unique⟩ := List.nodup_cons.mp h
    rcases List.mem_cons.mp hp with rfl | hp' <;> rcases List.mem_cons.mp hq with rfl | hq'
    · rfl
    · exact False.elim (fresh (List.mem_map.mpr ⟨q, hq', heq.symm⟩))
    · exact False.elim (fresh (List.mem_map.mpr ⟨p, hp', heq⟩))
    · exact ih unique hp' hq'

theorem docDisjoint_implies_no_shared_page {pages : List PageMeta}
    (unique : UniquePageIds pages) (h : DocDisjointSplits pages)
    {p q : PageMeta} (hp : p ∈ pages) (hq : q ∈ pages) (hne : p.split ≠ q.split) :
    p.docId ≠ q.docId ∧ p.pageId ≠ q.pageId := by
  exact ⟨fun e => hne (h p hp q hq e),
    fun e => hne (congrArg PageMeta.split (unique_key_eq unique hp hq e))⟩

theorem insert_cross_split_rejected {pages : List PageMeta} {p q : PageMeta}
    (hq : q ∈ pages) (same : p.docId = q.docId) (hne : p.split ≠ q.split) :
    ¬ DocDisjointSplits (p :: pages) := by
  intro h
  exact hne (h p (.head _) q (.tail _ hq) same)

inductive Winner where
  | winA | winB | tie
  deriving DecidableEq, Repr

def Winner.flip : Winner → Winner
  | .winA => .winB
  | .winB => .winA
  | .tie => .tie

inductive ShownFirst where
  | a | b | unrecorded
  deriving DecidableEq, Repr

def ShownFirst.flip : ShownFirst → ShownFirst
  | .a => .b
  | .b => .a
  | .unrecorded => .unrecorded

structure RawVote where
  pageId : String
  modelA : String
  modelB : String
  shownFirst : ShownFirst
  judgeModel : String
  winner : Winner
  isAutoTie : Bool := false

def RawVote.swap (v : RawVote) : RawVote :=
  { v with modelA := v.modelB, modelB := v.modelA,
           shownFirst := v.shownFirst.flip, winner := v.winner.flip }

structure VoteKey where
  pageId : String
  lo : String
  hi : String
  shownFirst : ShownFirst
  judgeModel : String
  ordered : lo < hi
  deriving DecidableEq, Repr

structure VoteVerdict where
  winner : Winner
  isAutoTie : Bool
  deriving DecidableEq, Repr

def RawVote.toEntry (v : RawVote) (h : v.modelA < v.modelB) : VoteKey × VoteVerdict :=
  (⟨v.pageId, v.modelA, v.modelB, v.shownFirst, v.judgeModel, h⟩, ⟨v.winner, v.isAutoTie⟩)

/-- A self-comparison has no canonical key. -/
def canonicalize (v : RawVote) : Option (VoteKey × VoteVerdict) :=
  if h : v.modelA < v.modelB then some (v.toEntry h)
  else if h : v.modelB < v.modelA then some (v.swap.toEntry h)
  else none

theorem swap_involutive (v : RawVote) : v.swap.swap = v := by
  cases v with
  | mk _ _ _ order _ winner _ => cases order <;> cases winner <;> rfl

theorem canonicalize_swap_invariant (v : RawVote) : canonicalize v.swap = canonicalize v := by
  unfold canonicalize
  simp only [swap_involutive, show v.swap.modelA = v.modelB from rfl,
    show v.swap.modelB = v.modelA from rfl]
  by_cases h : v.modelA < v.modelB
  · have rev : ¬ v.modelB < v.modelA := fun h' => Std.lt_irrefl (Std.lt_trans h h')
    simp [h, rev]
  · simp [h]

abbrev Shard := List (VoteKey × VoteVerdict)

inductive Conflict where | inconsistentVerdicts
  deriving DecidableEq, Repr

def lookup : Shard → VoteKey → Option VoteVerdict
  | [], _ => none
  | (k, v) :: rest, key => if k = key then some v else lookup rest key

def ValidShard (s : Shard) : Prop :=
  ∀ x ∈ s, ∀ y ∈ s, x.1 = y.1 → x.2 = y.2

instance (s : Shard) : Decidable (ValidShard s) := by unfold ValidShard; infer_instance

/-- Check the entire union, so conflicts within a single input also fail closed. -/
def Consistent (a b : Shard) : Prop := ValidShard (a ++ b)

instance (a b : Shard) : Decidable (Consistent a b) := inferInstanceAs (Decidable (ValidShard (a ++ b)))

def mergeShards (a b : Shard) : Except Conflict Shard :=
  if Consistent a b then .ok (a ++ b).eraseDups else .error .inconsistentVerdicts

def observe (r : Except Conflict Shard) (k : VoteKey) : Except Conflict (Option VoteVerdict) :=
  r.map (fun s => lookup s k)

theorem mergeShards_detects_conflict {a b : Shard} {k : VoteKey} {v w : VoteVerdict}
    (ha : (k, v) ∈ a) (hb : (k, w) ∈ b) (hne : v ≠ w) :
    mergeShards a b = .error .inconsistentVerdicts := by
  apply ite_eq_right
  intro h
  exact hne (h _ (List.mem_append_left b ha) _ (List.mem_append_right a hb) rfl)

theorem lookup_iff_mem {s : Shard} (h : ValidShard s) (k : VoteKey) (v : VoteVerdict) :
    lookup s k = some v ↔ (k, v) ∈ s := by
  induction s with
  | nil => simp [lookup]
  | cons x xs ih =>
    obtain ⟨k', v'⟩ := x
    have tail : ValidShard xs := fun a ha b hb => h a (.tail _ ha) b (.tail _ hb)
    by_cases e : k' = k
    · subst k'
      constructor
      · intro hl
        simp [lookup] at hl
        subst v'
        exact .head _
      · intro hm
        have eq : v' = v := h _ (.head _) _ hm rfl
        simp [lookup, eq]
    · simp [lookup, e, Ne.symm e, ih tail]

/-- A valid union's observations depend on membership only, not row order or multiplicity. -/
theorem observe_merge_eq {a b s : Shard} (same : ∀ e, e ∈ a ++ b ↔ e ∈ s) (k : VoteKey) :
    observe (mergeShards a b) k =
      if ValidShard s then .ok (lookup s k) else .error .inconsistentVerdicts := by
  have compat : Consistent a b ↔ ValidShard s := by
    simp only [Consistent, ValidShard, same]
  by_cases h : ValidShard s
  · have dedup : ValidShard (a ++ b).eraseDups := by
      simpa only [ValidShard, List.mem_eraseDups, same] using h
    rw [mergeShards, ite_eq_left (compat.mpr h), ite_eq_left h]
    change Except.ok (lookup (a ++ b).eraseDups k) = _
    have eq : ∀ v, lookup (a ++ b).eraseDups k = some v ↔ lookup s k = some v := by
      intro v
      rw [lookup_iff_mem dedup, lookup_iff_mem h, List.mem_eraseDups, same]
    cases ha : lookup (a ++ b).eraseDups k <;> cases hb : lookup s k <;> grind
  · rw [mergeShards, ite_eq_right (mt compat.mp h), ite_eq_right h]
    rfl

theorem mergeShards_idempotent {a : Shard} (h : ValidShard a) (k : VoteKey) :
    observe (mergeShards a a) k = .ok (lookup a k) := by
  rw [observe_merge_eq (s := a) (by simp), ite_eq_left h]

theorem mergeShards_comm (a b : Shard) (k : VoteKey) :
    observe (mergeShards a b) k = observe (mergeShards b a) k := by
  rw [observe_merge_eq (s := a ++ b) (by simp),
      observe_merge_eq (s := a ++ b) (by simp [or_comm])]

/-- Both groupings propagate errors, including a conflict across non-adjacent shards. -/
theorem mergeShards_assoc (a b c : Shard) (k : VoteKey) :
    observe ((mergeShards a b).bind (fun ab => mergeShards ab c)) k =
    observe ((mergeShards b c).bind (fun bc => mergeShards a bc)) k := by
  have left : ValidShard (a ++ b ++ c) → Consistent a b :=
    fun h x hx y hy => h x (List.mem_append_left c hx) y (List.mem_append_left c hy)
  have right : ValidShard (a ++ b ++ c) → Consistent b c := by
    rw [List.append_assoc]
    exact fun h x hx y hy => h x (List.mem_append_right a hx) y (List.mem_append_right a hy)
  let target : Except Conflict (Option VoteVerdict) :=
    if ValidShard (a ++ b ++ c) then .ok (lookup (a ++ b ++ c) k) else .error .inconsistentVerdicts
  apply Eq.trans (b := target)
  · rw [mergeShards]
    split
    · exact observe_merge_eq (s := a ++ b ++ c) (by simp [or_assoc]) k
    · rename_i h
      simp only [target, ite_eq_right (mt left h), Except.bind, observe, Except.map]
  · symm
    rw [mergeShards]
    split
    · exact observe_merge_eq (s := a ++ b ++ c) (by simp) k
    · rename_i h
      simp only [target, ite_eq_right (mt right h), Except.bind, observe, Except.map]

structure OutputKey where
  snapshotId : String
  runId : String
  pageId : String
  deriving DecidableEq, Repr

structure Output where
  key : OutputKey
  rawText : String
  status : String
  deriving DecidableEq, Repr

structure AlignedOutputs (snapshotId : String) (pages : List PageMeta) (rows : List Output) : Prop where
  unique : (rows.map Output.key).Nodup
  snapshot : ∀ r ∈ rows, r.key.snapshotId = snapshotId
  known : ∀ r ∈ rows, r.key.pageId ∈ pages.map PageMeta.pageId

def lookupOutput (rows : List Output) (key : OutputKey) : Option Output :=
  rows.find? (fun r => r.key == key)

variable {snapshotId : String} {pages : List PageMeta} {rows : List Output} {row : Output}

theorem output_lookup_deterministic (h : AlignedOutputs snapshotId pages rows)
    (hr : row ∈ rows) : lookupOutput rows row.key = some row := by
  unfold lookupOutput
  cases e : rows.find? (fun r => r.key == row.key) with
  | none => exact False.elim (List.find?_eq_none.mp e row hr (by simp))
  | some r =>
    have heq := List.find?_some e
    exact congrArg some (unique_key_eq h.unique (List.mem_of_find?_eq_some e) hr (eq_of_beq heq))

theorem unknown_page_rejected (hr : row ∈ rows) (unknown : row.key.pageId ∉ pages.map PageMeta.pageId) :
    ¬ AlignedOutputs snapshotId pages rows := fun h => unknown (h.known row hr)

theorem mismatched_snapshot_rejected (hr : row ∈ rows) (mismatch : row.key.snapshotId ≠ snapshotId) :
    ¬ AlignedOutputs snapshotId pages rows := fun h => mismatch (h.snapshot row hr)

/-- Every epoch pin must match the digest recomputed from that run's current outputs. -/
def ValidOutputDigests (pins : List (String × String)) (recomputed : String → Option String) : Prop :=
  ∀ pin ∈ pins, recomputed pin.1 = some pin.2

theorem output_digest_pinning_rejects_mutation {pins : List (String × String)}
    {recomputed : String → Option String} {runId digest digest' : String}
    (pinned : (runId, digest) ∈ pins) (modified : recomputed runId = some digest')
    (changed : digest' ≠ digest) : ¬ ValidOutputDigests pins recomputed := by
  intro valid
  exact changed (Option.some.inj (modified.symm.trans (valid _ pinned)))

end OcrBench
