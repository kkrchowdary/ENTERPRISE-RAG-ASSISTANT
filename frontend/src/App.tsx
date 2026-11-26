import { lazy, Suspense } from "react";

const Workspace = lazy(() => import("./pages/Workspace"));

export default function App() {
  return (
    <Suspense
      fallback={
        <main className="app-loading" aria-label="Loading workspace">
          <span className="loading-mark" aria-hidden="true" />
        </main>
      }
    >
      <Workspace />
    </Suspense>
  );
}
