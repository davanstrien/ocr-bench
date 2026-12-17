import OcrBench.Workspace

namespace OcrBench

/-- Unreduced fractions. Structural equality is stronger than equality of values. -/
structure Q where
  num : Int
  den : Nat
  positive : 0 < den
  deriving DecidableEq, Repr

namespace Q

def equiv (x y : Q) : Prop := x.num * y.den = y.num * x.den

theorem equiv_trans {x y z : Q} (xy : equiv x y) (yz : equiv y z) : equiv x z := by
  unfold equiv at *
  apply Int.eq_of_mul_eq_mul_right (Int.ofNat_ne_zero.mpr (Nat.ne_of_gt y.positive))
  rw [Int.mul_right_comm, xy, Int.mul_right_comm, yz, Int.mul_right_comm]

instance : Setoid Q where
  r := equiv
  iseqv := ⟨fun _ => rfl, fun h => Eq.symm h, equiv_trans⟩

instance (x y : Q) : Decidable (x ≈ y) := inferInstanceAs (Decidable (x.num * y.den = y.num * x.den))
instance : OfNat Q n := ⟨⟨n, 1, by decide⟩⟩
def le (x y : Q) : Prop := x.num * y.den ≤ y.num * x.den
def lt (x y : Q) : Prop := x.num * y.den < y.num * x.den
instance : LE Q := ⟨le⟩
instance : LT Q := ⟨lt⟩
instance (x y : Q) : Decidable (x ≤ y) := inferInstanceAs (Decidable (x.num * y.den ≤ y.num * x.den))
instance (x y : Q) : Decidable (x < y) := inferInstanceAs (Decidable (x.num * y.den < y.num * x.den))
instance : Add Q := ⟨fun x y =>
  ⟨x.num * y.den + y.num * x.den, x.den * y.den, Nat.mul_pos x.positive y.positive⟩⟩

def half (x : Q) : Q := ⟨x.num, 2 * x.den, Nat.mul_pos (by decide) x.positive⟩

theorem add_comm (a b : Q) : a + b = b + a := by
  change Q.mk _ _ _ = Q.mk _ _ _
  simp [Int.add_comm, Nat.mul_comm]

end Q

abbrev Scores := Q × Q

/-- Two units per win lets us sum a jury's votes before doing any division. -/
def halfPoints : Winner → Int
  | .winA => 2
  | .tie => 1
  | .winB => 0

def units (votes : List Winner) : Int := (votes.map halfPoints).sum

theorem units_complement (votes : List Winner) :
    units votes + units (votes.map Winner.flip) = 2 * (votes.length : Int) := by
  induction votes with
  | nil => rfl
  | cons v vs ih =>
    unfold units at *
    cases v <;> simp only [List.map_cons, Winner.flip, List.sum_cons, halfPoints,
      List.length_cons, Int.natCast_add, Int.natCast_one] <;> omega

def orderAvg (votes : List Winner) : Scores :=
  if h : 0 < votes.length then
    let pos := Nat.mul_pos (show 0 < 2 by decide) h
    (⟨units votes, 2 * votes.length, pos⟩, ⟨units (votes.map Winner.flip), 2 * votes.length, pos⟩)
  else (0, 0)

def meanScores (x y : Scores) : Scores := ((x.1 + y.1).half, (x.2 + y.2).half)

/-- Lists are buckets by first-shown model. An unobserved order gets no weight. -/
def pairScore (firstA firstB : List Winner) : Scores :=
  if firstA = [] then orderAvg firstB
  else if firstB = [] then orderAvg firstA
  else meanScores (orderAvg firstA) (orderAvg firstB)

/-- A common denominator is retained for the two sides of a single pair. -/
def FullWeight (s : Scores) : Prop := s.1.den = s.2.den ∧ s.1.num + s.2.num = s.1.den

theorem orderAvg_full {votes : List Winner} (h : votes ≠ []) : FullWeight (orderAvg votes) := by
  rw [orderAvg, dite_eq_left (List.length_pos_iff.mpr h)]
  exact ⟨rfl, by simpa only [Int.natCast_mul, show ((2 : Nat) : Int) = 2 from rfl] using units_complement votes⟩

theorem meanScores_full {x y : Scores} (hx : FullWeight x) (hy : FullWeight y) :
    FullWeight (meanScores x y) := by
  obtain ⟨dx, nx⟩ := hx
  obtain ⟨dy, ny⟩ := hy
  constructor
  · change 2 * (x.1.den * y.1.den) = 2 * (x.2.den * y.2.den)
    rw [dx, dy]
  · change (x.1.num * (y.1.den : Int) + y.1.num * x.1.den) +
      (x.2.num * y.2.den + y.2.num * x.2.den) = ↑(2 * (x.1.den * y.1.den))
    rw [← dx, ← dy, Int.natCast_mul, Int.natCast_mul, show ((2 : Nat) : Int) = 2 from rfl]
    grind

theorem FullWeight.conservation {s : Scores} (h : FullWeight s) : s.1 + s.2 ≈ 1 := by
  obtain ⟨d, n⟩ := h
  change (s.1.num * (s.2.den : Int) + s.2.num * s.1.den) * 1 = 1 * ↑(s.1.den * s.2.den)
  rw [← d, Int.mul_one, Int.one_mul, ← Int.add_mul, n, Int.natCast_mul]

theorem pair_weight_conservation (firstA firstB : List Winner)
    (observed : firstA ≠ [] ∨ firstB ≠ []) :
    (pairScore firstA firstB).1 + (pairScore firstA firstB).2 ≈ 1 := by
  apply FullWeight.conservation
  unfold pairScore
  split
  · apply orderAvg_full; grind
  · split
    · exact orderAvg_full (by assumption)
    · exact meanScores_full (orderAvg_full (by assumption)) (orderAvg_full (by assumption))

theorem hard_flip_is_exact_tie :
    (pairScore [.winA] [.winB]).1 ≈ (1 : Q).half ∧ (pairScore [.winA] [.winB]).2 ≈ (1 : Q).half := by
  decide

theorem soft_flip_is_three_quarters :
    (pairScore [.winA] [.tie]).1 ≈ (3 : Q).half.half ∧ (pairScore [.winA] [.tie]).2 ≈ (1 : Q).half.half := by
  decide

theorem orderAvg_flip (votes : List Winner) :
    orderAvg (votes.map Winner.flip) = (orderAvg votes).swap := by
  have inv : Winner.flip ∘ Winner.flip = id := by funext v; cases v <;> rfl
  simp only [orderAvg, List.length_map, List.map_map, inv, List.map_id_fun]
  split <;> rfl

theorem swap_symmetry (firstA firstB : List Winner) :
    pairScore (firstB.map Winner.flip) (firstA.map Winner.flip) = (pairScore firstA firstB).swap := by
  simp only [pairScore, List.map_eq_nil_iff, orderAvg_flip]
  by_cases ha : firstA = [] <;> by_cases hb : firstB = [] <;>
    simp [ha, hb, meanScores, Q.add_comm]

/-- The `shown_first = ""` bucket counts only when neither judged order was observed. -/
def pairScoreWithUnrecorded (firstA firstB unrecorded : List Winner) : Scores :=
  if firstA = [] ∧ firstB = [] then orderAvg unrecorded else pairScore firstA firstB

theorem unrecorded_dropped_when_judged_present (firstA firstB unrecorded : List Winner)
    (judged : firstA ≠ [] ∨ firstB ≠ []) :
    pairScoreWithUnrecorded firstA firstB unrecorded = pairScore firstA firstB := by
  exact ite_eq_right (by grind)

theorem pair_weight_conservation_with_unrecorded (firstA firstB unrecorded : List Winner)
    (observed : firstA ≠ [] ∨ firstB ≠ [] ∨ unrecorded ≠ []) :
    (pairScoreWithUnrecorded firstA firstB unrecorded).1 +
      (pairScoreWithUnrecorded firstA firstB unrecorded).2 ≈ 1 := by
  by_cases judged : firstA ≠ [] ∨ firstB ≠ []
  · rw [unrecorded_dropped_when_judged_present _ _ _ judged]
    exact pair_weight_conservation _ _ judged
  · rw [pairScoreWithUnrecorded, ite_eq_left (by grind)]
    exact (orderAvg_full (by grind)).conservation

theorem swap_symmetry_with_unrecorded (firstA firstB unrecorded : List Winner) :
    pairScoreWithUnrecorded (firstB.map Winner.flip) (firstA.map Winner.flip)
      (unrecorded.map Winner.flip) = (pairScoreWithUnrecorded firstA firstB unrecorded).swap := by
  simp only [pairScoreWithUnrecorded, List.map_eq_nil_iff, and_comm, orderAvg_flip, swap_symmetry]
  split <;> rfl

inductive PageOutcome where
  | win | tie | loss | selfFail | oppFail | bothFail
  deriving DecidableEq

/-- Scores in half-point units, including the excluded double failure. -/
def policyUnits : PageOutcome → Int × Int
  | .win | .oppFail => (2, 0)
  | .tie => (1, 1)
  | .loss | .selfFail => (0, 2)
  | .bothFail => (0, 0)

def fromUnits (n : Int) : Q := ⟨n, 2, by decide⟩

def policyScore (outcome : PageOutcome) : Scores :=
  (fromUnits (policyUnits outcome).1, fromUnits (policyUnits outcome).2)

def winPoints (pages : List PageOutcome) : Q :=
  fromUnits (pages.map (fun p => (policyUnits p).1)).sum

theorem double_failure_zero_weight :
    (policyScore .bothFail).1 ≈ 0 ∧ (policyScore .bothFail).2 ≈ 0 := by decide

theorem failing_never_improves_win_points (before after : List PageOutcome) (p : PageOutcome)
    (valid : p = .win ∨ p = .tie ∨ p = .loss) :
    winPoints (before ++ .selfFail :: after) ≤ winPoints (before ++ p :: after) ∧
    (p = .win ∨ p = .tie → winPoints (before ++ .selfFail :: after) < winPoints (before ++ p :: after)) := by
  change Q.le _ _ ∧ (_ → Q.lt _ _)
  rcases valid with rfl | rfl | rfl <;>
    simp [winPoints, Q.le, Q.lt, List.sum_append, fromUnits, policyUnits] <;> omega

def nonFailed : PageOutcome → Bool
  | .selfFail | .bothFail => false
  | _ => true

def covered (pages : List PageOutcome) : Nat := (pages.filter nonFailed).length

/-- Compare against the original sample size, never a denominator reduced by failures. -/
def Eligible (minCoverage : Q) (pages : List PageOutcome) : Prop :=
  minCoverage.num * pages.length ≤ (covered pages : Int) * minCoverage.den

theorem coverage_monotone_in_failures (before after : List PageOutcome) (p failure : PageOutcome)
    (ok : nonFailed p = true) (bad : failure = .selfFail ∨ failure = .bothFail) (minCoverage : Q) :
    covered (before ++ failure :: after) < covered (before ++ p :: after) ∧
    (¬ Eligible minCoverage (before ++ p :: after) → ¬ Eligible minCoverage (before ++ failure :: after)) := by
  have failed : nonFailed failure = false := by rcases bad with rfl | rfl <;> rfl
  have fewer : covered (before ++ failure :: after) < covered (before ++ p :: after) := by
    simp [covered, List.filter_append, ok, failed]
  refine ⟨fewer, fun old new => old ?_⟩
  have count : (covered (before ++ failure :: after) : Int) ≤ covered (before ++ p :: after) := by omega
  unfold Eligible at *
  simp only [List.length_append, List.length_cons] at *
  exact Int.le_trans new (Int.mul_le_mul_of_nonneg_right count (Int.natCast_nonneg _))

/-- Errors, timeouts, missing outputs and error sentinels all count as `failed`. -/
inductive RuleStatus where
  | ok | failed
  deriving DecidableEq, Repr

inductive RuleResult where
  | pass | fail
  deriving DecidableEq, Repr

def evalRule (s : RuleStatus) (pred : Bool) : RuleResult :=
  match s with
  | .ok => if pred then .pass else .fail
  | .failed => .fail

/-- Even `absent` and `blank_expect_empty` cannot pass on a failed output. -/
theorem failed_output_always_fails_rule (pred : Bool) : evalRule .failed pred = .fail := rfl

def passCount (xs : List (RuleStatus × Bool)) : Nat :=
  xs.countP (fun x => decide (evalRule x.1 x.2 = .pass))

/-- Keep the rule in the sample and change only its output status. -/
def replaceWithFailed (i : Nat) (xs : List (RuleStatus × Bool)) : List (RuleStatus × Bool) :=
  xs.modify i (fun x => (.failed, x.2))

theorem rule_failure_monotone (i : Nat) (xs : List (RuleStatus × Bool)) :
    passCount (replaceWithFailed i xs) ≤ passCount xs ∧
    (xs[i]?.map (fun x => evalRule x.1 x.2) = some .pass →
      passCount (replaceWithFailed i xs) < passCount xs) := by
  induction xs generalizing i with
  | nil => simp [replaceWithFailed]
  | cons x xs ih =>
    cases i with
    | zero =>
      simp +contextual [replaceWithFailed, passCount, List.countP_cons, failed_output_always_fails_rule]
    | succ i =>
      simpa [replaceWithFailed, passCount, List.countP_cons] using ih i

abbrev Model := String
abbrev WinWeights := Model → Model → Nat

/-- Work in a fixed slice; ties give positive weight to both directions.
    An unplayed model is neither an undefeated winner nor a winless loser. -/
def IsSeparatedTop (models : List Model) (W : WinWeights) (m : Model) : Prop :=
  (∀ n ∈ models, n ≠ m → W n m = 0) ∧ ∃ n ∈ models, m ≠ n ∧ W m n > 0

def IsSeparatedBottom (models : List Model) (W : WinWeights) (m : Model) : Prop :=
  (∀ n ∈ models, m ≠ n → W m n = 0) ∧ ∃ n ∈ models, n ≠ m ∧ W n m > 0

instance (models : List Model) (W : WinWeights) (m : Model) : Decidable (IsSeparatedTop models W m) := by
  unfold IsSeparatedTop; infer_instance

instance (models : List Model) (W : WinWeights) (m : Model) : Decidable (IsSeparatedBottom models W m) := by
  unfold IsSeparatedBottom; infer_instance

def filterOutSeparated (models : List Model) (W : WinWeights) : List Model :=
  models.filter (fun m => decide (¬ IsSeparatedTop models W m ∧ ¬ IsSeparatedBottom models W m))

def restrictWeights (kept : List Model) (W : WinWeights) : WinWeights :=
  fun x y => if x ∈ kept ∧ y ∈ kept then W x y else 0

/-- Paths stay inside the slice. Only a positive weight against a different model is an edge. -/
inductive Reaches (models : List Model) (W : WinWeights) (start : Model) : Model → Prop where
  | refl : start ∈ models → Reaches models W start start
  | step {x y : Model} : Reaches models W start x → x ∈ models → y ∈ models →
      x ≠ y → W x y > 0 → Reaches models W start y

variable {models : List Model} {W : WinWeights} {a b : Model}

/-- An interior vertex has both an incoming and an outgoing edge. -/
theorem reaches_filtered (path : Reaches models W a b)
    (ha : a ∈ filterOutSeparated models W) (hb : b ∈ filterOutSeparated models W) :
    Reaches (filterOutSeparated models W) (restrictWeights (filterOutSeparated models W) W) a b := by
  induction path with
  | refl => exact .refl ha
  | @step x y path hx hy ne pos ih =>
    have kept : x ∈ filterOutSeparated models W := by
      cases path with
      | refl => exact ha
      | step _ hp _ diff incoming =>
        apply List.mem_filter.mpr
        refine ⟨hx, decide_eq_true ?_⟩
        exact ⟨fun top => (Nat.ne_of_gt incoming) (top.1 _ hp diff),
               fun bottom => (Nat.ne_of_gt pos) (bottom.1 _ hy ne)⟩
    exact .step (ih kept) kept hb ne (by simpa [restrictWeights, kept, hb] using pos)

theorem reaches_original (path : Reaches (filterOutSeparated models W)
    (restrictWeights (filterOutSeparated models W) W) a b) : Reaches models W a b := by
  induction path with
  | refl h => exact .refl (List.mem_filter.mp h).1
  | step _ hx hy ne pos ih =>
    exact .step ih (List.mem_filter.mp hx).1 (List.mem_filter.mp hy).1 ne
      (by simpa [restrictWeights, hx, hy] using pos)

/-- At least two distinct candidates and directed reachability for every ordered pair.
    `via` specifies which vertices may be used as intermediates. -/
def Rankable (candidates via : List Model) (W : WinWeights) : Prop :=
  (∃ x ∈ candidates, ∃ y ∈ candidates, x ≠ y) ∧
  ∀ x ∈ candidates, ∀ y ∈ candidates, Reaches via W x y

theorem separated_filter_preserves_remaining_weights (models : List Model) (W : WinWeights) :
    let kept := filterOutSeparated models W
    let restricted := restrictWeights kept W
    (∀ x ∈ kept, ∀ y ∈ kept, restricted x y = W x y ∧
      (Reaches kept restricted x y ↔ Reaches models W x y)) ∧
    (Rankable kept kept restricted ↔ Rankable kept models W) := by
  intro kept restricted
  constructor
  · intro x hx y hy
    exact ⟨ite_eq_left ⟨hx, hy⟩, reaches_original, fun path => reaches_filtered path hx hy⟩
  · constructor
    · exact fun ⟨size, paths⟩ => ⟨size, fun x hx y hy => reaches_original (paths x hx y hy)⟩
    · exact fun ⟨size, paths⟩ => ⟨size, fun x hx y hy => reaches_filtered (paths x hx y hy) hx hy⟩

end OcrBench
