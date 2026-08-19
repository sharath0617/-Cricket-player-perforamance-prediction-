function initFranchiseChart() {
  const el = document.getElementById('franchiseChart');
  if (!el || !window.CricData) return;
  const labels = Object.keys(window.CricData.franchiseDistribution);
  const values = Object.values(window.CricData.franchiseDistribution);

  new Chart(el, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Players',
        data: values,
        borderWidth: 1
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } }
    }
  });
}

function initCoachPlayerCharts() {
  if (!window.PlayerChartData) return;

  Object.entries(window.PlayerChartData).forEach(([playerId, history]) => {
    const el = document.getElementById(`playerChart-${playerId}`);
    if (!el || !history.length) return;

    new Chart(el, {
      type: 'line',
      data: {
        labels: history.map(h => h.date),
        datasets: [
          {
            label: 'Runs',
            data: history.map(h => h.runs),
            tension: 0.25
          },
          {
            label: 'Wickets',
            data: history.map(h => h.wickets),
            tension: 0.25
          }
        ]
      },
      options: {
        responsive: true,
        plugins: { legend: { position: 'bottom' } }
      }
    });
  });
}

function initPlayerSelfChart() {
  const el = document.getElementById('playerSelfChart');
  if (!el || !window.PlayerSelfHistory) return;
  const history = window.PlayerSelfHistory;

  new Chart(el, {
    type: 'line',
    data: {
      labels: history.map(h => h.date),
      datasets: [
        {
          label: 'Runs',
          data: history.map(h => h.runs),
          tension: 0.3
        },
        {
          label: 'Strike Rate',
          data: history.map(h => h.strike_rate),
          tension: 0.3
        },
        {
          label: 'Wickets',
          data: history.map(h => h.wickets),
          tension: 0.3
        }
      ]
    },
    options: {
      responsive: true,
      plugins: { legend: { position: 'bottom' } }
    }
  });
}

function initRoleToggles() {
  const groups = document.querySelectorAll('[data-toggle-target]');
  groups.forEach((group) => {
    const targetId = group.getAttribute('data-toggle-target');
    const input = document.getElementById(targetId);
    if (!input) return;

    const buttons = group.querySelectorAll('.toggle-btn');
    buttons.forEach((btn) => {
      btn.addEventListener('click', () => {
        buttons.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        input.value = btn.dataset.value;
      });
    });
  });
}

function updateAuthSections() {
  const roleInput = document.getElementById('authRoleInput');
  if (!roleInput) return;
  const role = roleInput.value;
  const adminSection = document.querySelector('[data-role-section="admin"]');
  const otpSection = document.querySelector('[data-role-section="otp"]');
  const adminFields = document.querySelectorAll('[data-auth-field="admin"]');
  const otpFields = document.querySelectorAll('[data-auth-field="otp"]');

  const showAdmin = role === 'admin';
  if (adminSection) adminSection.style.display = showAdmin ? '' : 'none';
  if (otpSection) otpSection.style.display = showAdmin ? 'none' : '';

  adminFields.forEach((field) => {
    field.required = showAdmin;
  });
  otpFields.forEach((field) => {
    field.required = !showAdmin;
  });
}

function initNotificationPopups() {
  const messages = Array.isArray(window.UnreadNotifications) ? window.UnreadNotifications : [];
  if (!messages.length) return;

  let host = document.querySelector('.notification-popups');
  if (!host) {
    host = document.createElement('div');
    host.className = 'notification-popups';
    document.body.appendChild(host);
  }

  messages.forEach((msg, index) => {
    const popup = document.createElement('article');
    popup.className = 'notif-popup';
    popup.style.animationDelay = `${index * 120}ms`;
    const head = document.createElement('div');
    head.className = 'notif-head';
    head.textContent = 'New Update';
    const body = document.createElement('p');
    body.textContent = String(msg);
    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'btn secondary notif-close';
    closeBtn.textContent = 'Close';
    popup.appendChild(head);
    popup.appendChild(body);
    popup.appendChild(closeBtn);
    host.appendChild(popup);
    closeBtn.addEventListener('click', () => popup.remove());
  });
}

function calculateAgeFromDob(dobValue) {
  if (!dobValue) return '';
  const dob = new Date(dobValue);
  if (Number.isNaN(dob.getTime())) return '';
  const today = new Date();
  let age = today.getFullYear() - dob.getFullYear();
  const monthDiff = today.getMonth() - dob.getMonth();
  if (monthDiff < 0 || (monthDiff === 0 && today.getDate() < dob.getDate())) {
    age -= 1;
  }
  return age >= 0 ? String(age) : '';
}

function initAutoAgeFromDob() {
  const dobInputs = document.querySelectorAll('[data-age-source]');
  if (!dobInputs.length) return;

  dobInputs.forEach((dobInput) => {
    const form = dobInput.closest('form');
    if (!form) return;
    const ageInput = form.querySelector('[data-age-target]');
    if (!ageInput) return;

    const syncAge = () => {
      ageInput.value = calculateAgeFromDob(dobInput.value);
    };

    dobInput.addEventListener('change', syncAge);
    dobInput.addEventListener('input', syncAge);
    syncAge();
  });
}

document.addEventListener('DOMContentLoaded', () => {
  initRoleToggles();
  updateAuthSections();
  initAutoAgeFromDob();
  const authRoleInput = document.getElementById('authRoleInput');
  if (authRoleInput) {
    const observer = new MutationObserver(updateAuthSections);
    observer.observe(authRoleInput, { attributes: true, attributeFilter: ['value'] });
    document.querySelectorAll('[data-toggle-target="authRoleInput"] .toggle-btn').forEach((btn) => {
      btn.addEventListener('click', () => setTimeout(updateAuthSections, 0));
    });
  }
});
