import { Route, Routes } from 'react-router-dom';
import Layout from './components/Layout';
import Anomalies from './pages/Anomalies';
import DataManagement from './pages/DataManagement';
import Explain from './pages/Explain';
import ForecastPage from './pages/ForecastPage';
import MarketIntelligence from './pages/MarketIntelligence';
import ModelLab from './pages/ModelLab';
import Overview from './pages/Overview';
import Reports from './pages/Reports';
import SettingsPage from './pages/SettingsPage';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Overview />} />
        <Route path="price-forecast" element={<ForecastPage task="price" />} />
        <Route path="demand-forecast" element={<ForecastPage task="load" />} />
        <Route path="market-intelligence" element={<MarketIntelligence />} />
        <Route path="anomalies" element={<Anomalies />} />
        <Route path="explainable-ai" element={<Explain />} />
        <Route path="model-lab" element={<ModelLab />} />
        <Route path="data" element={<DataManagement />} />
        <Route path="reports" element={<Reports />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="*" element={<div className="p-10 text-center text-slate-500">Page not found</div>} />
      </Route>
    </Routes>
  );
}
