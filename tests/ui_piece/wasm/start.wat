;; Refused: has a start function, which would run at instantiation outside the call guard.
(module
  (import "env" "memory" (memory 1))
  (func $init)
  (start $init)
  (func (export "caliper_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "caliper_free") (param i32 i32)))
