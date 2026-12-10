document.addEventListener('DOMContentLoaded', () => {
    const $ = (id) => document.getElementById(id);

    const dropZone = $('dropZone');
    const fileInput = $('fileInput');
    const dropZoneContent = $('dropZoneContent');
    const previewWrapper = $('previewWrapper');
    const imagePreview = $('imagePreview');
    const removeBtn = $('removeBtn');
    const predictBtn = $('predictBtn');
    const spinner = $('spinner');
    const btnText = predictBtn.querySelector('.btn-text');

    const emptyState = $('emptyState');
    const resultsContent = $('resultsContent');
    const winnerNameVi = $('winnerNameVi');
    const winnerNameEn = $('winnerNameEn');
    const confidenceBadge = $('confidenceBadge');
    const flowerIcon = $('flowerIcon');
    const probList = $('probList');
    const modelWarning = $('modelWarning');
    const uncertaintyWarning = $('uncertaintyWarning');
    const uncertaintyText = $('uncertaintyText');

    const sampleCards = document.querySelectorAll('.sample-card');

    let selectedFile = null;

    const MAX_UPLOAD_MB = parseFloat(dropZone.dataset.maxUploadMb || '10');
    const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

    const flowerIcons = {
        'rose': '🌹',
        'daisy': '🌼',
        'lily': '🪷'
    };

    const fillClasses = {
        'rose': 'rose-fill',
        'daisy': 'daisy-fill',
        'lily': 'lily-fill'
    };

    function setModelWarning(isTrained) {
        if (!modelWarning) return;
        modelWarning.classList.toggle('hidden', isTrained);
    }

    function showError(message) {
        alert(`Lỗi: ${message}`);
    }

    setModelWarning(document.body.dataset.modelTrained !== 'false');

    dropZone.addEventListener('click', () => fileInput.click());

    dropZone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            fileInput.click();
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        resetFileInput();
    });

    function isFileDrag(e) {
        const types = e.dataTransfer?.types;
        return !!types && Array.from(types).includes('Files');
    }

    let dragDepth = 0;

    ['dragenter', 'dragover'].forEach((eventName) => {
        dropZone.addEventListener(eventName, (e) => {
            if (!isFileDrag(e)) return;
            e.preventDefault();
            e.stopPropagation();
            e.dataTransfer.dropEffect = 'copy';
            if (eventName === 'dragenter') dragDepth += 1;
            dropZone.classList.add('dragover');
        });
    });

    dropZone.addEventListener('dragleave', (e) => {
        if (!isFileDrag(e)) return;
        e.preventDefault();
        e.stopPropagation();
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0) dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dragDepth = 0;
        dropZone.classList.remove('dragover');

        const dataTransfer = e.dataTransfer;
        if (!dataTransfer) return;

        let file = dataTransfer.files?.[0];
        if (!file && dataTransfer.items) {
            const item = Array.from(dataTransfer.items).find((i) => i.kind === 'file');
            if (item) file = item.getAsFile();
        }

        if (file) {
            handleFileSelect(file);
        } else if (isFileDrag(e)) {
            showError('Không đọc được tệp vừa kéo vào. Hãy thử bấm vào khung để chọn tệp.');
        } else {
            showError('Chỉ hỗ trợ kéo & thả tệp ảnh từ máy tính. Nếu ảnh đang ở trang web khác, hãy tải về rồi kéo vào đây.');
        }
    });

    function isExternalDrag(e) {
        const types = e.dataTransfer?.types;
        if (!types) return false;
        const list = Array.from(types);
        return list.includes('Files') || list.includes('text/uri-list');
    }

    ['dragover', 'drop'].forEach((eventName) => {
        window.addEventListener(eventName, (e) => {
            if (!isExternalDrag(e)) return;
            e.preventDefault();
            if (eventName === 'drop') {
                dragDepth = 0;
                dropZone.classList.remove('dragover');
            }
        });
    });

    function isImageFile(file) {
        if (file.type) return file.type.startsWith('image/');
        return /\.(jpe?g|png|bmp|webp)$/i.test(file.name || '');
    }

    function handleFileSelect(file) {
        if (!isImageFile(file)) {
            showError('Vui lòng chọn tệp định dạng hình ảnh!');
            return;
        }

        if (file.size > MAX_UPLOAD_BYTES) {
            showError(`Ảnh ${(file.size / 1024 / 1024).toFixed(1)}MB vượt quá giới hạn ${MAX_UPLOAD_MB}MB. Vui lòng chọn ảnh nhỏ hơn.`);
            return;
        }

        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropZoneContent.classList.add('hidden');
            previewWrapper.classList.remove('hidden');
            predictBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    function resetFileInput() {
        selectedFile = null;
        fileInput.value = '';
        imagePreview.src = '';
        previewWrapper.classList.add('hidden');
        dropZoneContent.classList.remove('hidden');
        predictBtn.disabled = true;
        emptyState.classList.remove('hidden');
        resultsContent.classList.add('hidden');
        if (uncertaintyWarning) uncertaintyWarning.classList.add('hidden');
    }

    sampleCards.forEach(card => {
        card.addEventListener('click', async () => {
            const url = card.getAttribute('data-url');
            if (!url) return;

            try {
                const response = await fetch(url);
                if (!response.ok) {
                    throw new Error(`Không tải được ảnh mẫu (HTTP ${response.status}).`);
                }
                const blob = await response.blob();
                const filename = url.split('/').pop();
                handleFileSelect(new File([blob], filename, { type: blob.type || 'image/jpeg' }));
            } catch (error) {
                console.error(error);
                showError(error.message);
            }
        });
    });

    predictBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        predictBtn.disabled = true;
        btnText.classList.add('hidden');
        spinner.classList.remove('hidden');

        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });

            const payload = await response.json().catch(() => null);

            if (!response.ok) {
                const detail = payload?.detail || `HTTP ${response.status}`;
                throw new Error(detail);
            }

            if (payload?.success) {
                renderResults(payload.data);
            } else {
                throw new Error('Máy chủ trả về kết quả không hợp lệ.');
            }
        } catch (error) {
            console.error(error);
            showError(error.message);
        } finally {
            predictBtn.disabled = false;
            btnText.classList.remove('hidden');
            spinner.classList.add('hidden');
        }
    });

    function renderResults(data) {
        emptyState.classList.add('hidden');
        resultsContent.classList.remove('hidden');

        const winnerKey = data.prediction;
        winnerNameVi.textContent = data.prediction_vi;
        winnerNameEn.textContent = `Class ID: ${winnerKey}`;
        confidenceBadge.textContent = `${data.confidence_percentage}% Confidence`;
        flowerIcon.textContent = flowerIcons[winnerKey] || '🌸';

        setModelWarning(data.model_trained !== false);

        if (uncertaintyWarning) {
            const isUncertain = Boolean(data.is_uncertain);
            uncertaintyWarning.classList.toggle('hidden', !isUncertain);
            if (isUncertain && uncertaintyText) {
                const thresholdPct = Math.round((data.confidence_threshold ?? 0.8) * 100);
                uncertaintyText.textContent =
                    `Độ tin cậy thấp (${data.confidence_percentage}% < ngưỡng ${thresholdPct}%) — ảnh có thể không thuộc 3 loài hoa mục tiêu hoặc bị mờ/thiếu sáng.`;
            }
        }

        probList.innerHTML = '';

        const sortedProbs = Object.values(data.probabilities).sort((a, b) => b.percentage - a.percentage);

        sortedProbs.forEach(item => {
            const probItem = document.createElement('div');
            probItem.className = 'prob-item';

            const fillClass = fillClasses[item.name_en] || 'rose-fill';

            probItem.innerHTML = `
                <div class="prob-header">
                    <span>${flowerIcons[item.name_en] || '🌸'} ${item.name_vi} (${item.name_en})</span>
                    <span>${item.percentage}%</span>
                </div>
                <div class="prob-bar-container">
                    <div class="prob-bar-fill ${fillClass}" style="width: 0%;"></div>
                </div>
            `;

            probList.appendChild(probItem);

            setTimeout(() => {
                const barFill = probItem.querySelector('.prob-bar-fill');
                barFill.style.width = `${item.percentage}%`;
            }, 100);
        });
    }
});
