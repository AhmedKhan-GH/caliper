;; Declares no memory maximum, so the host's share of the module budget is the only cap.
(module
  (import "env" "memory" (memory 1))
  (func (export "caliper_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "caliper_free") (param i32 i32))
  (func (export "grow") (param i32) (result i32) (memory.grow (local.get 0))))
