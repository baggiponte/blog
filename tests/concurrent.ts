// Runs an async check across items with a fixed concurrency cap so read-only HTTP sweeps don't overload local dev servers.
export async function forEachConcurrent<T>(
  items: Iterable<T>,
  limit: number,
  fn: (item: T) => Promise<void>,
): Promise<void> {
  const iterator = items[Symbol.iterator]();
  await Promise.all(
    Array.from({ length: limit }, async () => {
      for (let next = iterator.next(); !next.done; next = iterator.next()) {
        await fn(next.value);
      }
    }),
  );
}
