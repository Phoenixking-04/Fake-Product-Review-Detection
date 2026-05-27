/* JavaScript utilities for the fraud detection system */

function navigateToPage(url) {
    window.location.href = url;
    return false;
}

function showAlert(message, type = 'info') {
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type}`;
    alertDiv.textContent = message;
    alertDiv.style.cssText = 'position:fixed;top:20px;right:20px;z-index:1000;padding:12px 20px;border-radius:4px;color:white;';
    
    if (type === 'success') alertDiv.style.backgroundColor = '#38a169';
    else if (type === 'error') alertDiv.style.backgroundColor = '#e53e3e';
    else alertDiv.style.backgroundColor = '#667eea';
    
    document.body.appendChild(alertDiv);
    
    setTimeout(() => {
        alertDiv.remove();
    }, 5000);
}

function formatTimestamp(timestamp) {
    return new Date(timestamp).toLocaleString();
}

function copyToClipboard(text) {
    navigator.clipboard.writeText(text).then(() => {
        showAlert('Copied to clipboard', 'success');
    }).catch(() => {
        showAlert('Failed to copy', 'error');
    });
}