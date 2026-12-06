import React, { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, Database, FileText, Gauge, Image as ImageIcon, Play, RefreshCw, Settings } from 'lucide-react';
import './styles.css';

const defaultForm = {
  datasetRoot: 'yolo_dataset/POE2.v5i.yolov11',
  splits: ['valid'],
  detectors: ['color', 'hybrid'],
  modelPath: 'runs/poe2_yolo11s_p2/weights/best.pt',
  templateP1: 'template_p1.png',
  templateP2: 'template_p2.png',
  distanceThreshold: 50,
  templateThreshold: 0.5,
  confidence: 0.4,
  warmup: 3,
};

const detectorLabels = {
  color: '颜色',
  hybrid: '颜色+模板',
  yolo: 'YOLO/ONNX',
};

function Metric({ label, value }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ToggleGroup({ options, value, onChange, labels = {} }) {
  const toggle = (item) => {
    const next = value.includes(item) ? value.filter((entry) => entry !== item) : [...value, item];
    onChange(next);
  };

  return (
    <div className="segmented">
      {options.map((item) => (
        <button key={item} className={value.includes(item) ? 'active' : ''} onClick={() => toggle(item)} type="button">
          {labels[item] || item}
        </button>
      ))}
    </div>
  );
}

function DatasetStatus({ dataset }) {
  if (!dataset) return <div className="muted">尚未读取数据集。</div>;

  return (
    <div className="split-grid">
      {Object.entries(dataset.splits).map(([name, split]) => (
        <div className="split" key={name}>
          <strong>{name}</strong>
          <span>{split.images} 张图片</span>
          <span>{split.labels} 个标注</span>
        </div>
      ))}
    </div>
  );
}

function OverallTable({ algorithms }) {
  const rows = Object.entries(algorithms || {});
  if (!rows.length) return null;

  return (
    <table>
      <thead>
        <tr>
          <th>算法</th>
          <th>样本</th>
          <th>双目标命中</th>
          <th>双目标命中率</th>
          <th>对调次数</th>
          <th>对调率</th>
          <th>平均耗时 ms</th>
          <th>P95 ms</th>
          <th>FPS</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([name, result]) => (
          <tr key={name}>
            <td>{detectorLabels[name] || name}</td>
            <td>{result.sample_count}</td>
            <td>{result.both_hit_count}</td>
            <td>{result.both_hit_rate.toFixed(3)}</td>
            <td>{result.swap_count ?? 0}</td>
            <td>{(result.swap_rate ?? 0).toFixed(3)}</td>
            <td>{result.latency.mean_ms.toFixed(2)}</td>
            <td>{result.latency.p95_ms.toFixed(2)}</td>
            <td>{result.latency.fps.toFixed(1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ClassTable({ algorithms }) {
  const rows = Object.entries(algorithms || {}).flatMap(([name, result]) =>
    Object.entries(result.classes).map(([className, metrics]) => ({ name, className, metrics })),
  );
  if (!rows.length) return null;

  return (
    <table>
      <thead>
        <tr>
          <th>算法</th>
          <th>目标</th>
          <th>精确率</th>
          <th>召回率</th>
          <th>F1</th>
          <th>平均误差 px</th>
          <th>TP</th>
          <th>FP</th>
          <th>FN</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ name, className, metrics }) => (
          <tr key={`${name}-${className}`}>
            <td>{detectorLabels[name] || name}</td>
            <td>{className}</td>
            <td>{metrics.precision.toFixed(3)}</td>
            <td>{metrics.recall.toFixed(3)}</td>
            <td>{metrics.f1.toFixed(3)}</td>
            <td>{metrics.mean_error_px.toFixed(2)}</td>
            <td>{metrics.tp}</td>
            <td>{metrics.fp}</td>
            <td>{metrics.fn}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function pointToMarker(point, imageSize, className, kind) {
  if (!point || !imageSize.width || !imageSize.height) return null;
  const [x, y] = point;
  const boxWidth = className === 'P1' ? 68 : 72;
  const boxHeight = 28;
  return {
    left: `${((x - boxWidth / 2) / imageSize.width) * 100}%`,
    top: `${((y - boxHeight / 2) / imageSize.height) * 100}%`,
    width: `${(boxWidth / imageSize.width) * 100}%`,
    height: `${(boxHeight / imageSize.height) * 100}%`,
    className: `marker ${className.toLowerCase()} ${kind}`,
    label: `${kind === 'gt' ? 'GT' : 'Pred'} ${className}`,
  };
}

function getPrimaryPoint(sample, className) {
  return sample.predictions[className]?.point || sample.ground_truth[className]?.[0] || null;
}

function CropCard({ sample, className, imageUrl, imageSize }) {
  const center = getPrimaryPoint(sample, className);
  const gtPoints = sample.ground_truth[className] || [];
  const predPoint = sample.predictions[className]?.point;
  const score = sample.score.classes[className];
  const cropSize = 96;

  if (!center || !imageSize.width || !imageSize.height) {
    return (
      <div className="crop-card">
        <div className="crop-title">{className}</div>
        <div className="crop-empty">无可放大的 GT 或预测点</div>
      </div>
    );
  }

  const [cx, cy] = center;
  const boxWidth = className === 'P1' ? 68 : 72;
  const boxHeight = 28;
  const left = Math.max(0, Math.min(imageSize.width - cropSize, cx - cropSize / 2));
  const top = Math.max(0, Math.min(imageSize.height - cropSize, cy - cropSize / 2));
  const markers = [
    ...gtPoints.map((point) => ({ point, kind: 'gt' })),
    ...(predPoint ? [{ point: predPoint, kind: 'pred' }] : []),
  ].map(({ point, kind }) => ({
    kind,
    left: `${((point[0] - boxWidth / 2 - left) / cropSize) * 100}%`,
    top: `${((point[1] - boxHeight / 2 - top) / cropSize) * 100}%`,
    width: `${(boxWidth / cropSize) * 100}%`,
    height: `${(boxHeight / cropSize) * 100}%`,
    label: kind === 'gt' ? 'GT' : 'Pred',
  }));

  return (
    <div className="crop-card">
      <div className="crop-title">
        <span>{className} 局部放大</span>
        <small>{score.tp ? '命中' : score.fn ? '未命中' : '无标注'} / 误差 {score.error_px == null ? '--' : score.error_px.toFixed(1)} px</small>
      </div>
      <div
        className={`crop-image ${className.toLowerCase()}`}
        style={{
          backgroundImage: `url("${imageUrl}")`,
          backgroundSize: `${(imageSize.width / cropSize) * 100}% ${(imageSize.height / cropSize) * 100}%`,
          backgroundPosition: `${(left / Math.max(1, imageSize.width - cropSize)) * 100}% ${(top / Math.max(1, imageSize.height - cropSize)) * 100}%`,
        }}
      >
        <span className="crop-cross horizontal" />
        <span className="crop-cross vertical" />
        {markers.map((marker, index) => (
          <span
            className={`crop-box ${className.toLowerCase()} ${marker.kind}`}
            style={{ left: marker.left, top: marker.top, width: marker.width, height: marker.height }}
            title={`${marker.kind === 'gt' ? 'GT' : '预测'} ${className}`}
            key={`${marker.kind}-${index}`}
          >
            <span>{marker.label}</span>
          </span>
        ))}
      </div>
      <div className="crop-meta">
        <span>GT: {gtPoints.length ? gtPoints.map((p) => `(${p[0]}, ${p[1]})`).join(' ') : '--'}</span>
        <span>预测: {predPoint ? `(${predPoint[0]}, ${predPoint[1]})` : '--'}</span>
      </div>
    </div>
  );
}

function SampleViewer({ result }) {
  const detectors = Object.keys(result?.details || {});
  const [detector, setDetector] = useState(detectors[0] || '');
  const samples = result?.details?.[detector] || [];
  const [sampleIndex, setSampleIndex] = useState(0);
  const [imageSize, setImageSize] = useState({ width: 0, height: 0 });

  useEffect(() => {
    setDetector(detectors[0] || '');
    setSampleIndex(0);
  }, [result]);

  useEffect(() => {
    setSampleIndex(0);
  }, [detector]);

  if (!result || !detectors.length) return null;

  const sample = samples[sampleIndex];
  if (!sample) return null;

  const imageUrl = `/api/image?path=${encodeURIComponent(sample.image_path)}`;
  const markers = ['P1', 'P2'].flatMap((className) => {
    const gt = (sample.ground_truth[className] || []).map((point) => pointToMarker(point, imageSize, className, 'gt'));
    const prediction = pointToMarker(sample.predictions[className]?.point, imageSize, className, 'pred');
    return [...gt, prediction].filter(Boolean);
  });

  return (
    <div className="panel sample-viewer">
      <h2><ImageIcon size={18} /> 单样本结果</h2>
      <div className="sample-controls">
        <label>
          算法
          <select value={detector} onChange={(event) => setDetector(event.target.value)}>
            {detectors.map((name) => (
              <option value={name} key={name}>{detectorLabels[name] || name}</option>
            ))}
          </select>
        </label>
        <label>
          样本
          <select value={sampleIndex} onChange={(event) => setSampleIndex(Number(event.target.value))}>
            {samples.map((entry, index) => (
              <option value={index} key={`${entry.image_path}-${index}`}>
                {index + 1}. {entry.split} / {entry.image_path.split(/[\\/]/).pop()}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="sample-grid">
        <div className="visual-column">
          <div className="image-stage">
            <img
              alt="测试样本"
              src={imageUrl}
              onLoad={(event) => setImageSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })}
            />
          {markers.map((marker, index) => (
            <span
              className={marker.className}
              style={{ left: marker.left, top: marker.top, width: marker.width, height: marker.height }}
              title={marker.label}
              key={`${marker.label}-${index}`}
            >
              <span>{marker.label}</span>
            </span>
          ))}
          </div>
          <div className="crop-grid">
            <CropCard sample={sample} className="P1" imageUrl={imageUrl} imageSize={imageSize} />
            <CropCard sample={sample} className="P2" imageUrl={imageUrl} imageSize={imageSize} />
          </div>
        </div>

        <div className="sample-detail">
          <div>
            <strong>图片</strong>
            <code>{sample.image_path}</code>
          </div>
          <div>
            <strong>标注</strong>
            <pre>{JSON.stringify(sample.ground_truth, null, 2)}</pre>
          </div>
          <div>
            <strong>预测</strong>
            <pre>{JSON.stringify(sample.predictions, null, 2)}</pre>
          </div>
          <div>
            <strong>评分</strong>
            <pre>{JSON.stringify(sample.score, null, 2)}</pre>
          </div>
        </div>
      </div>
    </div>
  );
}

function App() {
  const [form, setForm] = useState(defaultForm);
  const [dataset, setDataset] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const availableSamples = useMemo(() => {
    if (!dataset) return 0;
    return form.splits.reduce((total, split) => total + (dataset.splits[split]?.images || 0), 0);
  }, [dataset, form.splits]);

  const update = (key, value) => setForm((current) => ({ ...current, [key]: value }));

  const loadDataset = async () => {
    setError('');
    try {
      const response = await fetch(`/api/dataset?path=${encodeURIComponent(form.datasetRoot)}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || '读取数据集失败');
      setDataset(data);
    } catch (err) {
      setError(err.message);
    }
  };

  const runEvaluation = async () => {
    setLoading(true);
    setError('');
    setResult(null);
    try {
      const response = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || '评估失败');
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDataset();
  }, []);

  return (
    <main>
      <section className="toolbar">
        <div>
          <h1>P1/P2 识别评估</h1>
          <p>本地数据集与算法测试面板</p>
        </div>
        <button className="primary" onClick={runEvaluation} disabled={loading || !form.detectors.length} type="button">
          {loading ? <RefreshCw className="spin" size={18} /> : <Play size={18} />}
          <span>{loading ? '测试中' : '开始测试'}</span>
        </button>
      </section>

      <section className="layout">
        <aside>
          <div className="panel">
            <h2><Database size={18} /> 数据集</h2>
            <label>
              数据集目录
              <input value={form.datasetRoot} onChange={(event) => update('datasetRoot', event.target.value)} />
            </label>
            <button className="secondary" onClick={loadDataset} type="button">
              <RefreshCw size={16} />
              <span>刷新数据集</span>
            </button>
            <ToggleGroup options={['train', 'valid', 'test']} value={form.splits} onChange={(value) => update('splits', value)} />
            <DatasetStatus dataset={dataset} />
          </div>

          <div className="panel">
            <h2><Settings size={18} /> 算法</h2>
            <ToggleGroup options={['color', 'hybrid', 'yolo']} value={form.detectors} onChange={(value) => update('detectors', value)} labels={detectorLabels} />
            <label>
              YOLO 模型
              <input value={form.modelPath} onChange={(event) => update('modelPath', event.target.value)} />
            </label>
            <label>
              P1 模板
              <input value={form.templateP1} onChange={(event) => update('templateP1', event.target.value)} />
            </label>
            <label>
              P2 模板
              <input value={form.templateP2} onChange={(event) => update('templateP2', event.target.value)} />
            </label>
          </div>

          <div className="panel">
            <h2><Gauge size={18} /> 阈值</h2>
            <label>
              命中距离 px
              <input type="number" value={form.distanceThreshold} onChange={(event) => update('distanceThreshold', Number(event.target.value))} />
            </label>
            <label>
              模板阈值
              <input type="number" step="0.01" value={form.templateThreshold} onChange={(event) => update('templateThreshold', Number(event.target.value))} />
            </label>
            <label>
              YOLO 置信度
              <input type="number" step="0.01" value={form.confidence} onChange={(event) => update('confidence', Number(event.target.value))} />
            </label>
          </div>
        </aside>

        <section className="content">
          <div className="metrics-row">
            <Metric label="已选样本" value={availableSamples} />
            <Metric label="数据划分" value={form.splits.join(', ') || '--'} />
            <Metric label="算法" value={form.detectors.map((name) => detectorLabels[name] || name).join(', ') || '--'} />
          </div>

          {error && <div className="error">{error}</div>}

          <div className="panel results">
            <h2><Activity size={18} /> 总览</h2>
            {result ? <OverallTable algorithms={result.summary.algorithms} /> : <div className="empty">运行测试后显示总览指标。</div>}
          </div>

          <div className="panel results">
            <h2><Activity size={18} /> P1 / P2 指标</h2>
            {result ? <ClassTable algorithms={result.summary.algorithms} /> : <div className="empty">运行测试后显示 P1/P2 分项指标。</div>}
          </div>

          <SampleViewer result={result} />

          {result && (
            <div className="panel files">
              <h2><FileText size={18} /> 报告文件</h2>
              <code>{result.paths.markdown}</code>
              <code>{result.paths.summaryJson}</code>
              <code>{result.paths.detailsJson}</code>
            </div>
          )}
        </section>
      </section>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
