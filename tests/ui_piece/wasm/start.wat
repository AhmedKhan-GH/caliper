;; Loads, and its start function never returns: wasm.open must stop it with the frame deadline.
(module
  (import "env" "memory" (memory 1))
  (func $init (loop $l (br $l)))
  (start $init)
  (func (export "caliper_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "caliper_free") (param i32 i32)))
