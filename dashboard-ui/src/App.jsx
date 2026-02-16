import { Routes, Route } from 'react-router-dom';
import AppShell from './components/layout/AppShell';
import Dashboard from './pages/Dashboard';
import RunPipeline from './pages/RunPipeline';
import Executions from './pages/Executions';
import ExecutionDetail from './pages/ExecutionDetail';
import Models from './pages/Models';
import Telemetry from './pages/Telemetry';

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/" element={<Dashboard />} />
        <Route path="/run" element={<RunPipeline />} />
        <Route path="/executions" element={<Executions />} />
        <Route path="/executions/:id" element={<ExecutionDetail />} />
        <Route path="/models" element={<Models />} />
        <Route path="/telemetry" element={<Telemetry />} />
      </Route>
    </Routes>
  );
}
