#include "ThreadPool.h"

#include <algorithm>

namespace deepgo {

/**
 * Creates a thread pool object.
 * @param threads Number of threads (less than 1 becomes 1)
 */
ThreadPool::ThreadPool(int32_t threads)
    : _mutex(),
      _condition(),
      _threads(),
      _tasks(),
      _terminated(false) {
  // Adjust the thread count so that at least one task worker exists
  const int32_t thread_size = std::max(threads, 1);

  // Reserve capacity first so storage is not reallocated while starting workers
  _threads.reserve(thread_size);

  try {
    // Start each worker, which waits for and runs tasks
    for (int32_t i = 0; i < thread_size; i++) {
      _threads.emplace_back([this]() { _run(); });
    }
  } catch (...) {
    // Set the termination request in sync with the started workers
    {
      std::lock_guard<std::mutex> lock(_mutex);
      _terminated = true;
    }

    // Wake workers waiting for tasks so they see the termination request
    _condition.notify_all();

    // Wait until all started workers finish
    for (auto& thread : _threads) {
      thread.join();
    }

    // Propagate the cause of the thread start failure to the caller
    throw;
  }
}

/**
 * Destroys the thread pool object.
 */
ThreadPool::~ThreadPool() {
  {
    std::unique_lock<std::mutex> lock(_mutex);
    _terminated = true;
    _condition.notify_all();
  }

  for (auto& thread : _threads) {
    thread.join();
  }
}

/**
 * Submits a task for execution.
 * @param task task to execute
 */
void ThreadPool::submit(std::function<void()> task) {
  {
    std::unique_lock<std::mutex> lock(_mutex);
    _tasks.push(task);
  }

  _condition.notify_all();
}

/**
 * Worker function that executes tasks.
 */
void ThreadPool::_run() {
  while (true) {
    std::function<void()> task;

    {
      std::unique_lock<std::mutex> lock(_mutex);
      _condition.wait(lock, [this]() { return _terminated || !_tasks.empty(); });

      if (_terminated) {
        break;
      }

      task = _tasks.front();
      _tasks.pop();
    }

    task();
  }
}

/**
 * Returns the number of threads.
 * @return number of threads
 */
int32_t ThreadPool::getSize() {
  return static_cast<int32_t>(_threads.size());
}

}  // namespace deepgo
