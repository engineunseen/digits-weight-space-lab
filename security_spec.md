# Security Specification — Phase 0 (Payload-First TDD)

## 1. Data Invariants
1. **Master Gate & Owner Isolation**: Every document in `/users/{userId}` and `/users/{userId}/samples/{sampleId}` belongs strictly to the verified Google account whose `request.auth.uid == userId` and `request.auth.token.email_verified == true`.
2. **Subcollection Parent Integrity**: Every write to `/users/{userId}/samples/{sampleId}` requires the parent `/users/{userId}` document to exist (`exists(...)`), preventing orphaned sample documents.
3. **Strict Tensor & Label Bounds**: `input64x64` must be a list of exact size `4096`, `probabilities` exact size `11`, and `trueLabel`/`predictedLabel` integers in `[0, 10]`.
4. **No Ghost Fields & Immutable Metadata**: Creation validates `keys().hasAll(...) && keys().hasOnly(...)`. `createdAt` must equal `request.time`, and `id` / `ownerId` / `createdAt` are immutable once created.

## 2. The "Dirty Dozen" Attack Payloads (All Must Return `PERMISSION_DENIED`)
1. **Unauthenticated read/write**: `auth == null` reading `/users/alice/samples/s1`.
2. **Unverified email write**: `auth.uid == "alice", email_verified == false` creating `/users/alice`.
3. **Cross-user IDOR get**: `auth.uid == "bob"` reading `/users/alice/samples/s1`.
4. **Cross-user list scraping**: `auth.uid == "bob"` listing `/users/alice/samples`.
5. **Owner spoofing on create**: `auth.uid == "bob"` writing `/users/bob/samples/s1` with `ownerId: "alice"`.
6. **Ghost / Shadow field injection**: `auth.uid == "alice"` creating sample with extra `"isAdmin": true`.
7. **ID poisoning**: Document ID `"s1/../../etc/passwd"` or 500-char junk string (`!isValidId`).
8. **Out-of-range label**: `trueLabel: 99` or `predictedLabel: -1`.
9. **Malformed tensor size**: `input64x64` with `10` elements instead of `4096` (or `probabilities` with `3`).
10. **Forged server timestamp**: `createdAt: Timestamp(2000-01-01)` (`!= request.time`).
11. **Path/field mismatch**: `/users/alice/samples/s1` with `id: "different_id"`.
12. **Immutable field mutation on update**: Updating `ownerId` or `createdAt` on an existing sample.
