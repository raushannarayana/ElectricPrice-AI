import Plotly from 'plotly.js-cartesian-dist-min';
import createPlotlyComponent from 'react-plotly.js/factory';
import type { Config, Data, Layout } from 'plotly.js';
import { useApp } from '../store';

const PlotlyComponent = createPlotlyComponent(Plotly as any);
export const COLORS = { brand: '#06b6d4', amber: '#f59e0b', rose: '#f43f5e', emerald: '#10b981', violet: '#8b5cf6', slate: '#94a3b8', blue: '#3b82f6' };

export function Plot({ data, layout, height = 340, ariaLabel }: { data: Data[]; layout?: Partial<Layout>; height?: number; ariaLabel: string }) {
  const { dark } = useApp();
  const fg = dark ? '#cbd5e1' : '#334155';
  const grid = dark ? '#1e293b' : '#e2e8f0';
  const base: Partial<Layout> = {
    autosize: true, height, margin: { l: 52, r: 16, t: 24, b: 40 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter Variable, Inter, system-ui, sans-serif', size: 12, color: fg }, hovermode: 'x unified',
    legend: { orientation: 'h', y: -0.2 }, xaxis: { gridcolor: grid, zerolinecolor: grid, ...(layout?.xaxis as object) }, yaxis: { gridcolor: grid, zerolinecolor: grid, ...(layout?.yaxis as object) },
  };
  const config: Partial<Config> = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'] };
  return (
    <div role="img" aria-label={ariaLabel}>
      <PlotlyComponent data={data} layout={{ ...base, ...layout, xaxis: base.xaxis, yaxis: base.yaxis, ...(layout?.xaxis ? { xaxis: { ...base.xaxis, ...layout.xaxis } } : {}), ...(layout?.yaxis ? { yaxis: { ...base.yaxis, ...layout.yaxis } } : {}) }}
        config={config} style={{ width: '100%' }} useResizeHandler />
    </div>
  );
}
