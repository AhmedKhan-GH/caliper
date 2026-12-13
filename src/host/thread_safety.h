#pragma once
// Annotations for Clang Thread Safety Analysis (-Wthread-safety,
// https://clang.llvm.org/docs/ThreadSafetyAnalysis.html). They turn a comment such as
// "guarded by mu_" into a rule that the compiler checks. An access to an annotated member
// outside its mutex is then a warning. The macros are empty for other compilers.
//
// The analysis follows std::mutex with std::lock_guard and std::scoped_lock of one mutex. It
// does not follow std::unique_lock, a condition variable's predicate, or a lambda that runs
// under its caller's lock. Give such a lambda CALIPER_REQUIRES(mutex). Give a function that
// waits with std::unique_lock CALIPER_NO_THREAD_SAFETY_ANALYSIS and a comment that names the
// mutex. The analysis does not check constructors, destructors, or a pointer to a guarded
// member after the unlock.

#if defined(__clang__)
#define CALIPER_THREAD_ANNOTATION(x) __attribute__((x))
#else
#define CALIPER_THREAD_ANNOTATION(x)
#endif

// The member is read and written only with `mutex` held.
#define CALIPER_GUARDED_BY(mutex) CALIPER_THREAD_ANNOTATION(guarded_by(mutex))
// The caller of the function holds `mutex`.
#define CALIPER_REQUIRES(mutex) CALIPER_THREAD_ANNOTATION(requires_capability(mutex))
// The analysis skips the function body.
#define CALIPER_NO_THREAD_SAFETY_ANALYSIS CALIPER_THREAD_ANNOTATION(no_thread_safety_analysis)
