;; Refused: does not export caliper_alloc.
(module
  (import "env" "memory" (memory 1))
  (func (export "caliper_free") (param i32 i32)))
