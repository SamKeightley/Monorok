import { Component, ErrorInfo, ReactNode } from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface ErrorBoundaryProps {
  children: ReactNode;
  sectionLabel?: string;
  onResetToHome?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    errorMessage: '',
  };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error.message || 'An unexpected rendering error occurred.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('[Monorok Portal] Caught UI error:', error, info.componentStack);
  }

  private handleRetry = (): void => {
    this.setState({ hasError: false, errorMessage: '' });
  };

  render(): ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    const label = this.props.sectionLabel ?? 'this view';

    return (
      <section
        role="alert"
        className="mx-auto my-12 max-w-2xl px-5 lg:px-8"
      >
        <div className="mrk-card p-6 sm:p-8">
          <div className="flex items-start gap-3">
            <span
              className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border"
              style={{
                borderColor: 'var(--mrk-border-strong)',
                backgroundColor: 'var(--mrk-accent-soft)',
                color: 'var(--mrk-accent)',
              }}
            >
              <AlertTriangle className="h-5 w-5" aria-hidden="true" />
            </span>
            <div className="min-w-0 flex-1">
              <h2 className="font-display text-lg font-bold text-[var(--mrk-ink)]">
                Unable to render {label}
              </h2>
              <p
                className="mt-1.5 text-sm leading-relaxed"
                style={{ color: 'var(--mrk-ink-secondary)' }}
              >
                The interactive module encountered a runtime fault. Your browser state is intact
                and you can retry cleanly below.
              </p>
              <p
                className="mt-3 rounded-md border px-3 py-2 font-mono text-xs break-words"
                style={{
                  borderColor: 'var(--mrk-border)',
                  backgroundColor: 'var(--mrk-bg-elevated)',
                  color: 'var(--mrk-muted)',
                }}
              >
                {this.state.errorMessage}
              </p>
              <div className="mt-5 flex flex-wrap gap-2.5">
                <button
                  type="button"
                  onClick={this.handleRetry}
                  className="inline-flex items-center gap-1.5 rounded-md px-4 py-2 text-xs font-semibold cursor-pointer mrk-btn-primary"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Retry {label}</span>
                </button>
                {this.props.onResetToHome && (
                  <button
                    type="button"
                    onClick={() => {
                      this.handleRetry();
                      this.props.onResetToHome?.();
                    }}
                    className="inline-flex items-center rounded-md border px-4 py-2 text-xs font-semibold cursor-pointer"
                    style={{
                      borderColor: 'var(--mrk-border-strong)',
                      backgroundColor: 'var(--mrk-surface)',
                      color: 'var(--mrk-ink)',
                    }}
                  >
                    Return to Overview
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>
    );
  }
}
