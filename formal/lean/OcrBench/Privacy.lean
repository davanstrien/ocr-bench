import Std

namespace OcrBench

structure PublicRow where
  model : String
  rank : Nat
  status : String

abbrev Salt := String
abbrev Manifest := ByteArray
abbrev Digest := String

structure PrivateWorkspace where
  publicBoard : List PublicRow
  salt : Salt
  privateUri : String
  pageIds : List String
  docIds : List String
  ocrTexts : List String
  judgeReasons : List String

/-- The text chunk selection policy is supplied by the caller. -/
def PrivateWorkspace.secrets (w : PrivateWorkspace) (chunks : String → List String) : List String :=
  let ocrChunks := w.ocrTexts.flatMap chunks
  let reasonChunks := w.judgeReasons.flatMap chunks
  [w.salt, w.privateUri] ++ w.pageIds ++ w.docIds ++ ocrChunks ++ reasonChunks

def renderPublicRows (w : PrivateWorkspace) : List String :=
  w.publicBoard.map (fun row => s!"{row.rank}\t{row.model}\t{row.status}")

theorem allowlist_projection_noninterference (a b : PrivateWorkspace) (same : a.publicBoard = b.publicBoard) :
    renderPublicRows a = renderPublicRows b := by
  unfold renderPublicRows
  rw [same]

/-- Contiguous UTF-8 bytes, not subsequences or equality of whole strings. -/
def hasSubstr (file secret : String) : Prop :=
  List.IsInfix secret.toUTF8.toList file.toUTF8.toList

def scanBytes (needle : List UInt8) : List UInt8 → Bool
  | [] => needle.isEmpty
  | b :: bs => needle.isPrefixOf (b :: bs) || scanBytes needle bs

theorem scanBytes_iff (needle bytes : List UInt8) :
    scanBytes needle bytes = true ↔ List.IsInfix needle bytes := by
  induction bytes with
  | nil => simp [scanBytes, List.infix_nil]
  | cons b bs ih =>
    simp only [scanBytes, Bool.or_eq_true, List.isPrefixOf_iff_prefix, ih, List.infix_cons_iff]

/-- `files` can include decoded string views as well as the raw rendered files. -/
def verifyNoLeak (secrets files : List String) : Bool :=
  files.all (fun f => secrets.all (fun s => !scanBytes s.toUTF8.toList f.toUTF8.toList))

theorem verified_publish_no_leak {secrets files : List String} (ok : verifyNoLeak secrets files = true) :
    ∀ s ∈ secrets, ∀ f ∈ files, ¬ hasSubstr f s := by
  intro s hs f hf leak
  have clean := List.all_eq_true.mp (List.all_eq_true.mp ok f hf) s hs
  rw [(scanBytes_iff _ _).mpr leak] at clean
  contradiction

/-- Authored `pattern`, `before` and `after` strings are private, as is the rule ID. -/
structure RuleSpec where
  ruleId : String
  snippets : List String

def ruleSecrets (rules : List RuleSpec) : List String :=
  rules.flatMap (fun r => r.ruleId :: r.snippets)

def allSecrets (baseSecrets : List String) (rules : List RuleSpec) : List String :=
  baseSecrets ++ ruleSecrets rules

theorem verified_publish_no_rule_snippet_leak {baseSecrets files : List String} {rules : List RuleSpec}
    (ok : verifyNoLeak (allSecrets baseSecrets rules) files = true) :
    ∀ r ∈ rules, ∀ pat ∈ r.snippets, ∀ f ∈ files, ¬ hasSubstr f pat := by
  intro r hr pat hpat
  apply verified_publish_no_leak ok pat
  exact List.mem_append_right _ (List.mem_flatMap.mpr ⟨r, hr, List.mem_cons_of_mem _ hpat⟩)

/-- Only the salted digest crosses the public metadata boundary. -/
structure BoardMeta where
  saltedCommitment : Digest

def boardMeta (commit : Salt → Manifest → Digest) (salt : Salt) (m : Manifest) : BoardMeta :=
  ⟨commit salt m⟩

/-- Conditional non-interference, not a claim about the difficulty of guessing a salt.
    An additional injective unsalted fingerprint would break this equivalence. -/
theorem salted_board_meta_hides_manifest (commit : Salt → Manifest → Digest)
    (salt₁ salt₂ : Salt) (m₁ m₂ : Manifest)
    (same : commit salt₁ m₁ = commit salt₂ m₂) :
    boardMeta commit salt₁ m₁ = boardMeta commit salt₂ m₂ ∧
    (∀ unsaltedHash : Manifest → Digest, Function.Injective unsaltedHash → m₁ ≠ m₂ →
      (boardMeta commit salt₁ m₁, unsaltedHash m₁) ≠ (boardMeta commit salt₂ m₂, unsaltedHash m₂)) := by
  refine ⟨congrArg BoardMeta.mk same, ?_⟩
  intro unsaltedHash injective distinct eq
  exact distinct (injective (congrArg Prod.snd eq))

end OcrBench
