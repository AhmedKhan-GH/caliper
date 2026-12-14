;; Refused: needs 128 MiB at the start, more than the 64 MiB module budget of a piece.
(module
  (import "env" "memory" (memory 2048))
  (func (export "caliper_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "caliper_free") (param i32 i32)))
