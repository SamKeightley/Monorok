export function RouteSkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Loading Monorok page"
      className="mx-auto max-w-[1360px] px-5 py-14 lg:px-8"
    >
      <div className="space-y-4">
        <div
          className="h-5 w-44 rounded-full animate-pulse"
          style={{ backgroundColor: 'var(--mrk-surface-2)' }}
        />
        <div
          className="h-10 w-2/3 max-w-xl rounded-lg animate-pulse"
          style={{ backgroundColor: 'var(--mrk-surface-2)' }}
        />
        <div
          className="h-5 w-1/2 max-w-lg rounded animate-pulse"
          style={{ backgroundColor: 'var(--mrk-surface)' }}
        />
      </div>

      <div className="mt-10 grid grid-cols-1 gap-5 md:grid-cols-3">
        {[0, 1, 2].map((idx) => (
          <div
            key={idx}
            className="mrk-card h-44 animate-pulse p-6"
            style={{ backgroundColor: 'var(--mrk-surface)' }}
          />
        ))}
      </div>
      <span className="sr-only">Loading content…</span>
    </div>
  );
}
