// The model should never deadlock.
A[] not deadlock

// The done state should be reachable.
E<> P.done

// Reaching idle should lead to reaching done.
P.idle --> P.done
