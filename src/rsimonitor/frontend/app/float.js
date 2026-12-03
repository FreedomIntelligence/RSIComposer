/** Viewport position for a floating panel near a point, kept inside the window (flips left / up near an edge). */
export function floatAt(x, y, {width = 300, height = 120, gap = 14} = {}) {
  const left = x + gap + width > innerWidth - 8 ? Math.max(8, x - gap - width) : x + gap;
  const top = y + gap + height > innerHeight - 8 ? Math.max(8, y - gap - height) : y + gap;
  return {left: left + 'px', top: top + 'px'};
}
