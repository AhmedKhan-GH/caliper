;; Refused: imports a host function besides its memory.
(module
  (import "env" "memory" (memory 1))
  (import "env" "log" (func $log (param i32)))
  (func (export "caliper_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "caliper_free") (param i32 i32)))
