/**
 * Development-only diagnostic logging.
 *
 * `devLog` writes to the device console only in development builds
 * (`__DEV__`), so release builds never emit diagnostic noise. Callers
 * should still throttle high-frequency messages (for example, log the
 * first few events and then every Nth event).
 */
export function devLog(message: string, label?: string): void {
  if (typeof __DEV__ !== 'undefined' && __DEV__) {
    console.log(label ? `[${label}] ${message}` : message);
  }
}

/** Whether development-only diagnostic logging is currently enabled. */
export function isDevLogEnabled(): boolean {
  return typeof __DEV__ !== 'undefined' && __DEV__;
}
