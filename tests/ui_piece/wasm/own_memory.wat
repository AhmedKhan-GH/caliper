;; Refused: defines its own memory instead of importing env.memory.
(module
  (memory (export "memory") 1)
  (func (export "caliper_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "caliper_free") (param i32 i32)))
