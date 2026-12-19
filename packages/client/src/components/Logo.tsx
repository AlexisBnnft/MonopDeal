export function Logo({ size = 'lg' }: { size?: 'sm' | 'md' | 'lg' }) {
  return (
    <div className={`logo logo-${size}`} aria-label="Monopoly Deal">
      <span className="logo-monopoly">MONOPOLY</span>
      <span className="logo-deal">DEAL</span>
    </div>
  );
}
