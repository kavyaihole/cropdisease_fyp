const dropZone = document.querySelector('#dropZone');
const fileInput = document.querySelector('#fileInput');
const browseButton = document.querySelector('#browseButton');
const sampleButton = document.querySelector('#sampleButton');
const removeButton = document.querySelector('#removeButton');
const newScreenButton = document.querySelector('#newScreenButton');
const analyzeButton = document.querySelector('#analyzeButton');
const previewImage = document.querySelector('#previewImage');
const sampleStatus = document.querySelector('#sampleStatus');
const emptyResult = document.querySelector('#emptyResult');
const resultContent = document.querySelector('#resultContent');
const resultState = document.querySelector('#resultState');
let selectedFile = null;

function showPreview(fileName) {
  dropZone.classList.add('has-image');
  sampleStatus.textContent = fileName.toUpperCase().slice(0, 24);
  analyzeButton.disabled = false;
  resultState.textContent = 'READY TO ANALYZE';
  resultState.style.color = 'var(--moss)';
}

function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  selectedFile = file;
  const reader = new FileReader();
  reader.addEventListener('load', () => {
    previewImage.src = reader.result;
    previewImage.alt = `Preview of ${file.name}`;
    showPreview(file.name);
  });
  reader.readAsDataURL(file);
}

async function loadSample() {
  previewImage.src = '../test_images/19.jpg';
  previewImage.alt = 'Sample cotton leaf image';
  const response = await fetch('../test_images/19.jpg');
  const blob = await response.blob();
  selectedFile = new File([blob], '19.jpg', { type: 'image/jpeg' });
  showPreview('19.jpg · SAMPLE');
}

function resetScreen() {
  dropZone.classList.remove('has-image');
  previewImage.removeAttribute('src');
  fileInput.value = '';
  selectedFile = null;
  analyzeButton.disabled = true;
  sampleStatus.textContent = 'NO SAMPLE LOADED';
  resultState.textContent = 'AWAITING IMAGE';
  resultState.style.color = 'var(--gold)';
  emptyResult.hidden = false;
  resultContent.hidden = true;
}

async function analyzeImage() {
  if (!selectedFile) {
    resultState.textContent = 'CHOOSE A LOCAL IMAGE';
    return;
  }
  const formData = new FormData();
  formData.append('file', selectedFile);
  analyzeButton.disabled = true;
  resultState.textContent = 'ANALYZING';

  try {
    const response = await fetch('http://127.0.0.1:5001/predict', { method: 'POST', body: formData });
    if (!response.ok) throw new Error('Prediction request failed');
    const prediction = await response.json();
    document.querySelector('#diagnosisName').textContent = prediction.label;
    document.querySelector('#confidenceBadge').textContent = `${prediction.confidence.toFixed(1)}%`;
    document.querySelector('#confidenceValue').textContent = prediction.confidence >= 75 ? 'High confidence' : 'Review image quality';
    document.querySelector('#confidenceBar').style.width = `${prediction.confidence}%`;
    document.querySelector('#severityValue').textContent = `Level ${prediction.severity.level} · ${prediction.severity.label}`;
    document.querySelector('#affectedValue').textContent = `${prediction.severity.affected_percent.toFixed(1)}%`;
    document.querySelector('#recommendationText').textContent = prediction.recommendation;
    document.querySelector('#topPredictions').innerHTML = prediction.top3
      .map((item) => `<span>${item.label}<b>${item.confidence.toFixed(1)}%</b></span>`)
      .join('');
    resultState.textContent = 'SCREEN COMPLETE';
    emptyResult.hidden = true;
    resultContent.hidden = false;
  } catch (error) {
    resultState.textContent = 'BACKEND NOT CONNECTED';
  } finally {
    analyzeButton.disabled = false;
  }
}

browseButton.addEventListener('click', (event) => { event.stopPropagation(); fileInput.click(); });
dropZone.addEventListener('click', () => { if (!dropZone.classList.contains('has-image')) fileInput.click(); });
dropZone.addEventListener('keydown', (event) => { if ((event.key === 'Enter' || event.key === ' ') && !dropZone.classList.contains('has-image')) { event.preventDefault(); fileInput.click(); } });
fileInput.addEventListener('change', () => loadFile(fileInput.files[0]));
sampleButton.addEventListener('click', loadSample);
removeButton.addEventListener('click', (event) => { event.stopPropagation(); resetScreen(); });
newScreenButton.addEventListener('click', resetScreen);
analyzeButton.addEventListener('click', analyzeImage);
['dragenter', 'dragover'].forEach((eventName) => dropZone.addEventListener(eventName, (event) => { event.preventDefault(); dropZone.classList.add('is-dragging'); }));
['dragleave', 'drop'].forEach((eventName) => dropZone.addEventListener(eventName, (event) => { event.preventDefault(); dropZone.classList.remove('is-dragging'); }));
dropZone.addEventListener('drop', (event) => loadFile(event.dataTransfer.files[0]));
