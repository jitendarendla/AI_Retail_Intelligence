document.addEventListener('DOMContentLoaded', () => {
    // Global Chart & Dataset State Cache
    const charts = {};
    let cachedHistoryDatasets = [];
    let handlingUnauthorized = false;

    async function safeParseJson(res, fallbackMsg = 'Unexpected server response.') {
        const text = await res.text();
        if (!text) {
            return {
                detail: (res.status === 502 || res.status === 503 || res.status === 504)
                    ? `Server timed out or restarted while handling this request (HTTP ${res.status}). Please wait a moment and try again.`
                    : fallbackMsg
            };
        }
        try {
            return JSON.parse(text);
        } catch (e) {
            return {
                detail: (res.status === 502 || res.status === 503 || res.status === 504)
                    ? `Server timed out or ran out of memory (HTTP ${res.status}). Try a smaller file or wait a moment.`
                    : fallbackMsg
            };
        }
    }

    async function authFetch(url, options = {}) {
        const token = localStorage.getItem('retail_ai_token');
        const headers = Object.assign({}, options.headers || {});
        if (token) {
            headers['Authorization'] = `Bearer ${token}`;
        }

        const res = await fetch(url, { ...options, credentials: 'same-origin', headers });
        if (res.status === 401 && !handlingUnauthorized) {
            handlingUnauthorized = true;
            localStorage.removeItem('retail_ai_token');
            localStorage.removeItem('retail_ai_user');
            resetDashboardState();
            showHomePage();
            const loginModal = document.getElementById('loginModal');
            if (loginModal) {
                loginModal.style.display = 'flex';
                if (typeof renderGoogleButtons === 'function') renderGoogleButtons();
            }
            showToast('Please sign in to access your workspace.', 'info');
            setTimeout(() => { handlingUnauthorized = false; }, 1500);
        }
        return res;
    }

    function resetDashboardState() {
        Object.keys(charts).forEach((key) => {
            if (charts[key]) {
                try { charts[key].destroy(); } catch (e) {}
                delete charts[key];
            }
        });

        const setText = (id, text) => {
            const el = document.getElementById(id);
            if (el) el.textContent = text;
        };

        setText('kpiRevenue', '£0');
        setText('kpiOrders', '0');
        setText('kpiCustomers', '0');
        setText('kpiProducts', '0');
        setText('kpiAvgOrder', '£0.00');

        setText('rfMAE', '£0');
        setText('rfRMSE', '£0');
        setText('rfR2', '0.0000');

        const setPersonaZero = (cntId, spendId, subtitle) => {
            setText(cntId, '0');
            const spendEl = document.getElementById(spendId);
            if (spendEl) spendEl.innerHTML = `Spend: £0<br>${subtitle}`;
        };
        setPersonaZero('cntVIP', 'spendVIP', 'High-value repeat accounts');
        setPersonaZero('cntLoyal', 'spendLoyal', 'Regular repeat purchasing');
        setPersonaZero('cntRegular', 'spendRegular', 'Baseline purchasing patterns');
        setPersonaZero('cntRisk', 'spendRisk', 'High recency gap, re-engagement candidate');

        const emptyBanner = document.getElementById('emptyDashboardBanner');
        if (emptyBanner) emptyBanner.style.display = 'none';

        const auditBody = document.querySelector('#summaryAuditTable tbody');
        if (auditBody) {
            auditBody.innerHTML = '<tr><td colspan="2" style="text-align:center; color:var(--text-muted); padding:16px;">No active dataset uploaded yet.</td></tr>';
        }

        cachedHistoryDatasets = [];
        const historyBody = document.querySelector('#historyTable tbody');
        if (historyBody) {
            historyBody.innerHTML = '<tr><td colspan="8" style="text-align:center; padding:24px; color:var(--text-muted);">No datasets uploaded yet.</td></tr>';
        }

        const chatPill = document.getElementById('floatChatDatasetPill');
        if (chatPill) chatPill.textContent = 'No Active Dataset';

        const chatHist = document.getElementById('floatChatHistory');
        if (chatHist) {
            chatHist.innerHTML = '<div class="chat-msg chat-assistant">Hello. Upload a dataset first, then ask me questions about your revenue trends, customer segments, top items, and market basket rules.</div>';
        }

        const uploadStatus = document.getElementById('uploadStatus');
        if (uploadStatus) {
            uploadStatus.style.display = 'none';
            uploadStatus.innerHTML = '';
        }

        // Default back to Dashboard tab for the active session
        document.querySelectorAll('.sidebar .nav-item').forEach(n => n.classList.remove('active'));
        const dashNav = document.querySelector('.sidebar .nav-item[data-tab="dashboard"]');
        if (dashNav) dashNav.classList.add('active');
        document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
        const dashTab = document.getElementById('tab-dashboard');
        if (dashTab) dashTab.classList.add('active');
    }

    // Initialize View Navigation & App
    if (window.lucide) lucide.createIcons();
    initViewRouter();
    initAuth();
    initDashboardNav();
    initUploadHandlers();
    initProfileHandlers();
    initEventListeners();

    function escapeHtml(val) {
        if (val === null || val === undefined) return '';
        return String(val)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    // Toast Notification System (plain text safe against XSS)
    function showToast(message, type = 'success') {
        const container = document.getElementById('toastContainer');
        const toast = document.createElement('div');
        toast.className = 'toast';
        toast.style.borderColor = type === 'success' ? '#10A37F' : (type === 'info' ? '#383838' : '#EF4444');
        toast.textContent = String(message || '');
        container.appendChild(toast);
        setTimeout(() => {
            toast.style.opacity = '0';
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    }
    window.showToast = showToast;

    // Contact Form Handler
    const contactForm = document.getElementById('contactForm');
    if (contactForm) {
        contactForm.addEventListener('submit', (e) => {
            e.preventDefault();
            const name = document.getElementById('contactName').value.trim();
            showToast(`Thank you ${name}. Your message has been received.`);
            contactForm.reset();
        });
    }

    // ========================================================
    // 🧭 1. VIEW ROUTING (Home Page <-> Dashboard)
    // ========================================================
    function initViewRouter() {
        const homeSection = document.getElementById('homePageSection');
        const dashSection = document.getElementById('dashboardSection');
        const loginModal = document.getElementById('loginModal');

        // Check if user already authenticated
        const token = localStorage.getItem('retail_ai_token');
        const userJson = localStorage.getItem('retail_ai_user');

        if (token && userJson) {
            // Default to Dashboard if logged in
            showDashboard();
        } else {
            // Default to Home page
            showHomePage();
        }

        // Navigation Button Listeners
        const btnHomeSignIn = document.getElementById('btnHomeSignIn');
        if (btnHomeSignIn) {
            btnHomeSignIn.addEventListener('click', () => {
                loginModal.style.display = 'flex';
                renderGoogleButtons();
            });
        }

        const btnCloseAuth = document.getElementById('btnCloseAuthModal');
        if (btnCloseAuth) {
            btnCloseAuth.addEventListener('click', () => {
                loginModal.style.display = 'none';
            });
        }

        const btnHeroGetStarted = document.getElementById('btnHeroGetStarted');
        if (btnHeroGetStarted) {
            btnHeroGetStarted.addEventListener('click', () => {
                const currentToken = localStorage.getItem('retail_ai_token');
                if (currentToken) {
                    showDashboard();
                } else {
                    loginModal.style.display = 'flex';
                    renderGoogleButtons();
                }
            });
        }

        const btnHeroViewDocs = document.getElementById('btnHeroViewDocs');
        if (btnHeroViewDocs) {
            btnHeroViewDocs.addEventListener('click', () => {
                const templ = document.getElementById('templatesSection');
                if (templ) templ.scrollIntoView({ behavior: 'smooth' });
            });
        }

        const btnNavBackHome = document.getElementById('btnNavBackHome');
        if (btnNavBackHome) {
            btnNavBackHome.addEventListener('click', () => {
                showHomePage();
            });
        }
    }

    function showHomePage() {
        document.getElementById('homePageSection').style.display = 'block';
        document.getElementById('dashboardSection').style.display = 'none';
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    function isImageAvatar(avatar) {
        if (!avatar || typeof avatar !== 'string') return false;
        return (
            avatar.startsWith('https://') ||
            avatar.startsWith('http://') ||
            /^data:image\/(png|jpeg|jpg|gif|webp);base64,/i.test(avatar)
        );
    }

    function applyUserUI(user) {
        if (!user) return;
        const hasImg = isImageAvatar(user.avatar);

        const badge = document.getElementById('userBadgeName');
        if (badge) {
            badge.textContent = '';
            if (hasImg) {
                const img = document.createElement('img');
                img.src = user.avatar;
                img.alt = 'Avatar';
                img.style.cssText = 'width:18px; height:18px; border-radius:50%; vertical-align:middle; margin-right:6px; object-fit:cover;';
                badge.appendChild(img);
            }
            badge.appendChild(document.createTextNode(user.full_name || user.username || 'User'));
        }

        const renderAvatarInto = (elId) => {
            const el = document.getElementById(elId);
            if (!el) return;
            el.innerHTML = '';
            if (hasImg) {
                const img = document.createElement('img');
                img.src = user.avatar;
                img.alt = 'Avatar';
                img.style.cssText = 'width:68px; height:68px; border-radius:50%; object-fit:cover; display:block;';
                el.appendChild(img);
            } else {
                el.innerHTML = `<i data-lucide="user" style="width:28px; height:28px; color:var(--text-primary);"></i>`;
            }
        };
        renderAvatarInto('profAvatar');
        renderAvatarInto('editProfAvatar');

        const fullNameParts = (user.full_name || '').trim().split(' ');
        const firstName = user.first_name || fullNameParts[0] || '';
        const lastName = user.last_name || fullNameParts.slice(1).join(' ');
        const displayFullName = `${firstName} ${lastName}`.trim() || user.full_name || user.username || 'Retail User';

        // 1. Update Read-Only Profile View
        const setViewText = (id, val, fallback = 'Not set') => {
            const el = document.getElementById(id);
            if (!el) return;
            const clean = (val || '').trim();
            if (clean) {
                el.textContent = clean;
                el.classList.remove('profile-detail-empty');
            } else {
                el.textContent = fallback;
                el.classList.add('profile-detail-empty');
            }
        };

        setViewText('viewProfFullName', displayFullName, 'Retail User');
        setViewText('viewProfEmail', user.email, 'user@company.com');
        setViewText('viewProfFirstName', firstName);
        setViewText('viewProfLastName', lastName);
        setViewText('viewProfEmailVal', user.email);
        setViewText('viewProfPhone', user.phone);
        setViewText('viewProfLanguage', user.default_language || 'English', 'English');
        setViewText('viewProfDirection', user.direction || 'System Default', 'System Default');
        setViewText('viewProfFacebook', user.facebook);
        setViewText('viewProfLinkedin', user.linkedin);
        setViewText('viewProfSkype', user.skype);
        setViewText('viewProfSignature', user.email_signature);

        // 2. Sync Edit Profile Modal Form Inputs
        const setVal = (id, val) => {
            const el = document.getElementById(id);
            if (el) el.value = val || '';
        };
        setVal('profFirstName', firstName);
        setVal('profLastName', lastName);
        setVal('profEmailInput', user.email || '');
        setVal('profPhone', user.phone || '');
        setVal('profLanguage', user.default_language || 'English');
        setVal('profDirection', user.direction || 'System Default');
        setVal('profFacebook', user.facebook || '');
        setVal('profLinkedin', user.linkedin || '');
        setVal('profSkype', user.skype || '');
        setVal('profSignature', user.email_signature || '');

        if (window.lucide) lucide.createIcons();
    }

    async function loadUserProfile() {
        const token = localStorage.getItem('retail_ai_token');
        if (!token) return false;
        try {
            const res = await authFetch('/api/profile');
            if (!res.ok) return false;
            const data = await res.json();
            if (data.success && data.user) {
                localStorage.setItem('retail_ai_user', JSON.stringify(data.user));
                applyUserUI(data.user);
                return true;
            }
        } catch (e) {
            console.warn('Profile fetch notice:', e);
        }
        return false;
    }

    async function showDashboard() {
        resetDashboardState();
        document.getElementById('homePageSection').style.display = 'none';
        document.getElementById('dashboardSection').style.display = 'block';

        const userJson = localStorage.getItem('retail_ai_user');
        if (userJson) {
            applyUserUI(JSON.parse(userJson));
        }

        // Initialize Lucide icons
        if (window.lucide) lucide.createIcons();

        // Verify active session before populating user workspace
        const isAuthed = await loadUserProfile();
        if (!isAuthed) return;

        // Load User-Scoped Dashboard Data (prime cache cleanly before secondary calls)
        await loadDashboard();
        loadCatalogProducts();
        loadDatasetHistory();
        loadDbStatistics();
    }

    // ========================================================
    // 🔐 2. AUTHENTICATION & GOOGLE OAUTH
    // ========================================================
    let GOOGLE_CLIENT_ID = '';

    async function loadAuthConfig() {
        try {
            const res = await fetch('/api/auth/config');
            if (res.ok) {
                const cfg = await res.json();
                if (cfg && cfg.google_client_id) {
                    GOOGLE_CLIENT_ID = cfg.google_client_id;
                }
            }
        } catch (e) {}

        if (!GOOGLE_CLIENT_ID) {
            document.querySelectorAll('.google-auth-wrapper, .auth-divider').forEach(el => {
                el.style.display = 'none';
            });
        }
    }

    function initAuth() {
        // Tab Switching in Auth Modal
        const tabBtnSignIn = document.getElementById('tabBtnSignIn');
        const tabBtnRegister = document.getElementById('tabBtnRegister');
        const signInPanel = document.getElementById('signInPanel');
        const registerPanel = document.getElementById('registerPanel');
        const errDiv = document.getElementById('loginError');
        const succDiv = document.getElementById('loginSuccess');

        if (tabBtnSignIn && tabBtnRegister) {
            tabBtnSignIn.addEventListener('click', () => {
                tabBtnSignIn.classList.add('active');
                tabBtnRegister.classList.remove('active');
                signInPanel.style.display = 'block';
                registerPanel.style.display = 'none';
                errDiv.style.display = 'none';
                succDiv.style.display = 'none';
                renderGoogleButtons();
            });

            tabBtnRegister.addEventListener('click', () => {
                tabBtnRegister.classList.add('active');
                tabBtnSignIn.classList.remove('active');
                signInPanel.style.display = 'none';
                registerPanel.style.display = 'block';
                errDiv.style.display = 'none';
                succDiv.style.display = 'none';
                renderGoogleButtons();
            });
        }

        // Custom Google Auth Button Listeners
        const btnCustomGoogleSignIn = document.getElementById('btnCustomGoogleSignIn');
        if (btnCustomGoogleSignIn) {
            btnCustomGoogleSignIn.addEventListener('click', triggerGoogleAuthFlow);
        }

        const btnCustomGoogleSignUp = document.getElementById('btnCustomGoogleSignUp');
        if (btnCustomGoogleSignUp) {
            btnCustomGoogleSignUp.addEventListener('click', triggerGoogleAuthFlow);
        }

        // Initialize Google Identity Services after checking runtime auth config
        loadAuthConfig().finally(() => {
            if (GOOGLE_CLIENT_ID) {
                initGoogleAuth();
            }
        });

        // Login Action
        document.getElementById('btnLogin').addEventListener('click', performLogin);

        // Register Action
        const btnRegister = document.getElementById('btnRegister');
        if (btnRegister) {
            btnRegister.addEventListener('click', performRegister);
        }

        // Logout Action
        document.getElementById('btnLogout').addEventListener('click', async () => {
            const currentToken = localStorage.getItem('retail_ai_token');
            try {
                await fetch('/api/auth/logout', {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: Object.assign(
                        { 'Content-Type': 'application/json' },
                        currentToken ? { 'Authorization': `Bearer ${currentToken}` } : {}
                    ),
                    body: '{}'
                });
            } catch (e) {}
            localStorage.removeItem('retail_ai_token');
            localStorage.removeItem('retail_ai_user');
            resetDashboardState();
            showToast('Signed out successfully.', 'info');
            showHomePage();
        });
    }

    // Google Identity Services & OAuth 2.0 Setup
    let googleTokenClient = null;

    function initGoogleAuth() {
        if (!GOOGLE_CLIENT_ID) return;
        if (window.google && window.google.accounts) {
            // 1. Initialize Credential ID client
            if (window.google.accounts.id) {
                try {
                    google.accounts.id.initialize({
                        client_id: GOOGLE_CLIENT_ID,
                        callback: handleGoogleCredentialResponse,
                        auto_select: false,
                        cancel_on_tap_outside: true
                    });
                } catch (e) {
                    console.warn('Google id initialization note:', e);
                }
            }

            // 2. Initialize OAuth 2.0 Token Client (Popup flow for custom button)
            if (window.google.accounts.oauth2) {
                try {
                    googleTokenClient = google.accounts.oauth2.initTokenClient({
                        client_id: GOOGLE_CLIENT_ID,
                        scope: 'email profile openid',
                        callback: async (tokenResponse) => {
                            if (tokenResponse && tokenResponse.access_token) {
                                await handleGoogleAccessToken(tokenResponse.access_token);
                            } else if (tokenResponse && tokenResponse.error) {
                                handleGoogleAuthError(tokenResponse.error_description || tokenResponse.error);
                            }
                        },
                        error_callback: (err) => {
                            handleGoogleAuthError(err && err.message ? err.message : 'Google Cloud origin verification check');
                        }
                    });
                } catch (e) {
                    console.warn('Google oauth2 initialization note:', e);
                }
            }
        } else {
            setTimeout(initGoogleAuth, 300);
        }
    }

    function triggerGoogleAuthFlow() {
        const errDiv = document.getElementById('loginError');
        const succDiv = document.getElementById('loginSuccess');
        if (errDiv) errDiv.style.display = 'none';

        // 1. Try Google OAuth 2.0 Token Client (Official popup)
        if (googleTokenClient) {
            try {
                googleTokenClient.requestAccessToken({ prompt: 'select_account' });
                return;
            } catch (e) {
                console.warn('requestAccessToken error:', e);
            }
        }

        // 2. Try Google One-Tap / ID prompt
        if (window.google && window.google.accounts && window.google.accounts.id) {
            try {
                google.accounts.id.prompt((notification) => {
                    if (notification.isNotDisplayed() || notification.isSkippedMoment()) {
                        fallbackGoogleOAuthPopup();
                    }
                });
                return;
            } catch (e) {
                console.warn('google.accounts.id.prompt error:', e);
            }
        }

        // 3. Fallback Popup
        fallbackGoogleOAuthPopup();
    }

    function fallbackGoogleOAuthPopup() {
        const redirectUri = window.location.origin;
        const authUrl = `https://accounts.google.com/o/oauth2/v2/auth?client_id=${GOOGLE_CLIENT_ID}&redirect_uri=${encodeURIComponent(redirectUri)}&response_type=token&scope=openid%20email%20profile&prompt=select_account`;
        const popup = window.open(authUrl, 'GoogleSignIn', 'width=520,height=630,status=no,toolbar=no,menubar=no');

        if (!popup || popup.closed || typeof popup.closed === 'undefined') {
            const errDiv = document.getElementById('loginError');
            if (errDiv) {
                errDiv.textContent = 'Pop-up was blocked by browser. Please allow popups for this site.';
                errDiv.style.display = 'block';
            }
            return;
        }

        const timer = setInterval(() => {
            try {
                if (popup.closed) {
                    clearInterval(timer);
                    return;
                }
                if (popup.location.href.includes(redirectUri)) {
                    const hash = popup.location.hash;
                    popup.close();
                    clearInterval(timer);
                    if (hash) {
                        const params = new URLSearchParams(hash.substring(1));
                        const accessToken = params.get('access_token');
                        if (accessToken) {
                            handleGoogleAccessToken(accessToken);
                        }
                    }
                }
            } catch (e) {}
        }, 500);
    }

    function handleGoogleAuthError(errMsg) {
        const errDiv = document.getElementById('loginError');
        if (errDiv) {
            errDiv.innerHTML = `Google OAuth Notice: ${escapeHtml(errMsg)}<br><small style="color:var(--text-secondary);">Ensure <code>${escapeHtml(window.location.origin)}</code> is in <strong>Authorized JavaScript origins</strong> in Google Cloud Console.</small>`;
            errDiv.style.display = 'block';
        }
    }

    async function handleGoogleAccessToken(accessToken) {
        const errDiv = document.getElementById('loginError');
        const succDiv = document.getElementById('loginSuccess');

        try {
            if (errDiv) errDiv.style.display = 'none';
            if (succDiv) {
                succDiv.textContent = 'Verifying Google account...';
                succDiv.style.display = 'block';
            }

            const res = await fetch('/api/auth/google', {
                method: 'POST',
                credentials: 'same-origin',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({access_token: accessToken})
            });

            const data = await safeParseJson(res, 'Google sign-in failed.');
            if (!res.ok) {
                if (succDiv) succDiv.style.display = 'none';
                if (errDiv) {
                    errDiv.textContent = data.detail || 'Google sign-in failed.';
                    errDiv.style.display = 'block';
                }
                return;
            }
            localStorage.setItem('retail_ai_token', data.token);
            localStorage.setItem('retail_ai_user', JSON.stringify(data.user));

            if (succDiv) {
                succDiv.textContent = 'Signed in successfully. Opening dashboard...';
                succDiv.style.display = 'block';
            }

            setTimeout(() => {
                document.getElementById('loginModal').style.display = 'none';
                if (succDiv) succDiv.style.display = 'none';
                showToast(`Signed in as ${data.user.full_name || data.user.email}.`);
                showDashboard();
            }, 600);

        } catch (ex) {
            if (succDiv) succDiv.style.display = 'none';
            if (errDiv) {
                errDiv.textContent = `Server connection error: ${ex.message}`;
                errDiv.style.display = 'block';
            }
        }
    }

    async function handleGoogleCredentialResponse(response) {
        const errDiv = document.getElementById('loginError');
        const succDiv = document.getElementById('loginSuccess');

        if (!response || !response.credential) {
            if (errDiv) {
                errDiv.textContent = 'Google authentication was not completed.';
                errDiv.style.display = 'block';
            }
            return;
        }

        try {
            if (errDiv) errDiv.style.display = 'none';
            if (succDiv) {
                succDiv.textContent = 'Authenticating with Google...';
                succDiv.style.display = 'block';
            }

            const res = await fetch('/api/auth/google', {
                method: 'POST',
                credentials: 'same-origin',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({credential: response.credential})
            });

            const data = await safeParseJson(res, 'Google sign-in failed.');
            if (!res.ok) {
                if (succDiv) succDiv.style.display = 'none';
                if (errDiv) {
                    errDiv.textContent = data.detail || 'Google sign-in failed.';
                    errDiv.style.display = 'block';
                }
                return;
            }
            localStorage.setItem('retail_ai_token', data.token);
            localStorage.setItem('retail_ai_user', JSON.stringify(data.user));

            if (succDiv) {
                succDiv.textContent = 'Signed in successfully. Opening dashboard...';
                succDiv.style.display = 'block';
            }

            setTimeout(() => {
                document.getElementById('loginModal').style.display = 'none';
                if (succDiv) succDiv.style.display = 'none';
                showToast(`Signed in as ${data.user.full_name || data.user.email}.`);
                showDashboard();
            }, 600);

        } catch (ex) {
            if (succDiv) succDiv.style.display = 'none';
            if (errDiv) {
                errDiv.textContent = `Server connection error during Google sign-in: ${ex.message}`;
                errDiv.style.display = 'block';
            }
        }
    }

    async function performLogin() {
        const username = document.getElementById('loginUser').value.trim();
        const password = document.getElementById('loginPass').value.trim();
        const errDiv = document.getElementById('loginError');

        if (!username || !password) {
            errDiv.textContent = 'Please enter both username or email and password.';
            errDiv.style.display = 'block';
            return;
        }

        try {
            const res = await fetch('/api/auth/login', {
                method: 'POST',
                credentials: 'same-origin',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({username, password})
            });

            const data = await safeParseJson(res, 'Login failed.');
            if (!res.ok) {
                errDiv.textContent = data.detail || 'Login failed.';
                errDiv.style.display = 'block';
                return;
            }
            localStorage.setItem('retail_ai_token', data.token);
            localStorage.setItem('retail_ai_user', JSON.stringify(data.user));

            errDiv.style.display = 'none';
            document.getElementById('loginModal').style.display = 'none';
            
            showToast(`Welcome back, ${data.user.full_name || data.user.username}! Signed in successfully.`);
            showDashboard();
        } catch (e) {
            errDiv.textContent = 'Connection error with server.';
            errDiv.style.display = 'block';
        }
    }

    async function performRegister() {
        const fullName = document.getElementById('regFullName').value.trim();
        const username = document.getElementById('regUser').value.trim();
        const email = document.getElementById('regEmail').value.trim();
        const role = 'Retail Analyst';
        const password = document.getElementById('regPass').value.trim();
        const errDiv = document.getElementById('loginError');
        const succDiv = document.getElementById('loginSuccess');

        if (!username || !email || !password || !fullName) {
            errDiv.textContent = 'Please fill out all registration fields.';
            errDiv.style.display = 'block';
            return;
        }

        try {
            const res = await fetch('/api/auth/register', {
                method: 'POST',
                credentials: 'same-origin',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    username,
                    email,
                    password,
                    full_name: fullName,
                    role,
                    company: 'Enterprise Suite'
                })
            });

            const data = await safeParseJson(res, 'Registration failed.');
            if (!res.ok) {
                errDiv.textContent = data.detail || 'Registration failed.';
                errDiv.style.display = 'block';
                succDiv.style.display = 'none';
                return;
            }
            localStorage.setItem('retail_ai_token', data.token);
            localStorage.setItem('retail_ai_user', JSON.stringify(data.user));

            errDiv.style.display = 'none';
            succDiv.textContent = 'Account created. Opening dashboard...';
            succDiv.style.display = 'block';

            setTimeout(() => {
                document.getElementById('loginModal').style.display = 'none';
                showToast(`Welcome, ${data.user.full_name}. Account created.`);
                showDashboard();
            }, 600);

        } catch (e) {
            errDiv.textContent = 'Server error during account registration.';
            errDiv.style.display = 'block';
        }
    }

    // ========================================================
    // 🗄️ 3. SYSTEM HEALTH & METRICS
    // ========================================================
    async function loadDbStatistics() {
        if (!localStorage.getItem('retail_ai_token')) return;
        try {
            const res = await authFetch('/api/db/stats');
            if (!res.ok) return;
            const data = await res.json();

            // Header Pill
            const dbBadge = document.getElementById('dbStatusLabel');
            if (dbBadge) {
                dbBadge.textContent = 'Engine Active';
            }

            // Profile Tab Stats
            if (document.getElementById('profTotalUsers')) {
                document.getElementById('profTotalUsers').textContent = data.total_registered_users || 3;
                document.getElementById('profTotalChats').textContent = data.total_logged_chat_queries || 0;
            }
        } catch (e) {
            console.warn('Error loading system stats:', e);
        }
    }

    // ========================================================
    // 🧭 4. DASHBOARD SIDEBAR NAVIGATION (Matches Hand Sketch)
    // ========================================================
    function initDashboardNav() {
        const navItems = document.querySelectorAll('.sidebar .nav-item');
        navItems.forEach(item => {
            item.addEventListener('click', () => {
                const targetTab = item.getAttribute('data-tab');
                if (!targetTab) return;

                navItems.forEach(n => n.classList.remove('active'));
                item.classList.add('active');

                // Switch Tab Content
                document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
                const activeTab = document.getElementById(`tab-${targetTab}`);
                if (activeTab) activeTab.classList.add('active');

                // Trigger tab-specific loaders
                if (targetTab === 'dashboard') loadDashboard();
                if (targetTab === 'analytics') loadAnalytics();
                if (targetTab === 'prediction') loadPrediction();
                if (targetTab === 'history') loadDatasetHistory();
                if (targetTab === 'profile') loadUserProfile();
            });
        });

        // Notification Bell Dropdown Toggle
        const btnBell = document.getElementById('btnNotificationBell');
        const notifDropdown = document.getElementById('notificationDropdown');
        if (btnBell && notifDropdown) {
            btnBell.addEventListener('click', (e) => {
                e.stopPropagation();
                notifDropdown.style.display = notifDropdown.style.display === 'none' ? 'block' : 'none';
            });

            document.addEventListener('click', () => {
                notifDropdown.style.display = 'none';
            });
        }
    }

    // ========================================================
    // 5. DATASET HISTORY & SELECTION
    // ========================================================
    function renderHistoryTable(datasets) {
        const tbody = document.querySelector('#historyTable tbody');
        if (!tbody) return;
        tbody.innerHTML = '';

        if (!datasets || datasets.length === 0) {
            const searchInput = document.getElementById('historySearchInput');
            const hasQuery = Boolean(searchInput && searchInput.value.trim());
            const tr = document.createElement('tr');
            tr.innerHTML = `<td colspan="8" style="text-align:center; padding:24px; color:var(--text-muted);">${hasQuery ? 'No matching datasets found in history.' : 'No datasets uploaded yet. Go to Upload Dataset to add your first file.'}</td>`;
            tbody.appendChild(tr);
            return;
        }

        datasets.forEach(d => {
            const tr = document.createElement('tr');
            const safeId = escapeHtml(d.dataset_id);
            tr.innerHTML = `
                <td>${d.is_active ? '<span class="pill pill-emerald">Active</span>' : '<span class="pill pill-indigo">Archived</span>'}</td>
                <td><strong>${escapeHtml(d.filename)}</strong></td>
                <td>${escapeHtml(d.upload_time)}</td>
                <td>${Number(d.cleaned_rows || 0).toLocaleString()}</td>
                <td><strong>£${Number(d.total_revenue || 0).toLocaleString()}</strong></td>
                <td>${Number(d.total_customers || 0).toLocaleString()}</td>
                <td>${Number(d.total_products || 0).toLocaleString()}</td>
                <td>
                    ${d.is_active ? 
                        '<span style="color:#10B981; font-weight:600; font-size:0.8125rem;">Active</span>' : 
                        `<div style="display:flex; gap:6px;">
                            <button class="btn-secondary btn-select-ds" data-id="${safeId}" style="padding:4px 10px; font-size:0.75rem;">Select</button>
                            ${!d.is_default ? `<button class="btn-secondary btn-delete-ds" data-id="${safeId}" style="padding:4px 8px; font-size:0.75rem; color:#F87171;">Delete</button>` : ''}
                        </div>`}
                </td>
            `;
            tbody.appendChild(tr);
        });

        // Add Listeners to Select Buttons
        document.querySelectorAll('.btn-select-ds').forEach(btn => {
            btn.addEventListener('click', async (e) => {
                const dsId = e.currentTarget.getAttribute('data-id');
                await switchActiveDataset(dsId);
            });
        });

        // Add Listeners to Delete Buttons
        document.querySelectorAll('.btn-delete-ds').forEach(btn => {
            btn.addEventListener('click', async (e) => {
                const dsId = e.currentTarget.getAttribute('data-id');
                if (confirm('Permanently delete this dataset?')) {
                    await deleteDataset(dsId);
                }
            });
        });
    }

    function filterHistoryTable() {
        const input = document.getElementById('historySearchInput');
        const clearBtn = document.getElementById('btnClearHistorySearch');
        const countPill = document.getElementById('historyMatchCount');
        const query = input ? input.value.trim().toLowerCase() : '';

        if (clearBtn) clearBtn.style.display = query ? 'inline-block' : 'none';

        if (!query) {
            if (countPill) countPill.style.display = 'none';
            renderHistoryTable(cachedHistoryDatasets);
            return;
        }

        const filtered = cachedHistoryDatasets.filter(d => {
            const statusText = d.is_active ? 'active' : 'archived';
            return (
                (d.filename || '').toLowerCase().includes(query) ||
                (d.upload_time || '').toLowerCase().includes(query) ||
                statusText.includes(query)
            );
        });

        if (countPill) {
            countPill.textContent = `${filtered.length} match${filtered.length === 1 ? '' : 'es'}`;
            countPill.style.display = 'inline-flex';
        }
        renderHistoryTable(filtered);
    }

    async function loadDatasetHistory() {
        if (!localStorage.getItem('retail_ai_token')) return;
        const res = await authFetch('/api/datasets');
        if (!res.ok) return;
        const data = await res.json();
        cachedHistoryDatasets = Array.isArray(data.datasets) ? data.datasets : [];

        const chatPill = document.getElementById('floatChatDatasetPill');
        const activeLabel = document.getElementById('activeDatasetLabel');
        let activeDs = null;
        cachedHistoryDatasets.forEach(d => {
            if (d.is_active) activeDs = d;
        });

        if (activeDs) {
            if (activeLabel) activeLabel.textContent = `Active: ${activeDs.filename}`;
            if (chatPill) chatPill.textContent = `QA: ${activeDs.filename}`;
        } else {
            if (activeLabel) activeLabel.textContent = 'No Active Dataset';
            if (chatPill) chatPill.textContent = 'No Active Dataset';
        }

        filterHistoryTable();
    }

    async function switchActiveDataset(dsId) {
        const res = await authFetch(`/api/datasets/select/${dsId}`, {method: 'POST'});
        if (!res.ok) return;
        const data = await res.json();
        if (data.success) {
            showToast(`Active dataset switched to: ${data.metadata.filename}`);
            loadDatasetHistory();
            loadDashboard();
            loadAnalytics();
            loadCatalogProducts();
            loadPrediction();
            loadDbStatistics();
        }
    }

    async function deleteDataset(dsId) {
        const res = await authFetch(`/api/datasets/${dsId}`, {method: 'DELETE'});
        if (!res.ok) return;
        const data = await res.json();
        if (data.success) {
            showToast('Dataset deleted.', 'info');
            loadDatasetHistory();
            loadDashboard();
            loadAnalytics();
            loadCatalogProducts();
            loadPrediction();
            loadDbStatistics();
        }
    }

    // ========================================================
    // 6. REAL-TIME DATASET UPLOAD (Dedicated Page)
    // ========================================================
    function initUploadHandlers() {
        const dropzone = document.getElementById('uploadDropzone');
        const btnBrowse = document.getElementById('btnBrowseUploadFile');
        const fileInput = document.getElementById('fileInput');
        const statusDiv = document.getElementById('uploadStatus');

        if (btnBrowse && fileInput) {
            btnBrowse.addEventListener('click', (e) => {
                e.stopPropagation();
                fileInput.click();
            });
        }

        if (dropzone && fileInput) {
            dropzone.addEventListener('click', () => fileInput.click());
            dropzone.addEventListener('dragover', (e) => {
                e.preventDefault();
                dropzone.style.background = '#1C1C1C';
                dropzone.style.borderColor = '#555555';
            });
            dropzone.addEventListener('dragleave', () => {
                dropzone.style.background = '#141414';
                dropzone.style.borderColor = '#2A2A2A';
            });
            dropzone.addEventListener('drop', (e) => {
                e.preventDefault();
                dropzone.style.background = '#141414';
                dropzone.style.borderColor = '#2A2A2A';
                if (e.dataTransfer.files.length > 0) uploadDatasetFile(e.dataTransfer.files[0]);
            });
        }

        if (fileInput) {
            fileInput.addEventListener('change', () => {
                if (fileInput.files.length > 0) uploadDatasetFile(fileInput.files[0]);
            });
        }

        async function uploadDatasetFile(file) {
            const safeName = escapeHtml(file.name);
            statusDiv.style.display = 'block';
            statusDiv.innerHTML = `<span style="color:var(--text-secondary);">Processing <strong>${safeName}</strong> and running analytical models...</span>`;

            const formData = new FormData();
            formData.append('file', file);

            try {
                const res = await authFetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });

                let data = await safeParseJson(res, 'Upload failed.');
                if (!res.ok) {
                    statusDiv.innerHTML = `<span style="color:#EF4444;">Upload error: ${escapeHtml(data.detail || 'Upload failed.')}</span>`;
                    if (fileInput) fileInput.value = '';
                    return;
                }

                // Poll background upload job so large files never hit proxy HTTP timeouts
                if (data.status === 'processing' && data.job_id) {
                    const startedAt = Date.now();
                    let consecutiveErrors = 0;
                    while (true) {
                        const elapsedSec = Math.round((Date.now() - startedAt) / 1000);
                        statusDiv.innerHTML = `<span style="color:var(--text-secondary);">Processing <strong>${safeName}</strong> and running analytical models... (${elapsedSec}s)</span>`;
                        await new Promise(r => setTimeout(r, 2000));

                        let pollRes;
                        let pollData;
                        try {
                            pollRes = await authFetch(`/api/upload/status/${encodeURIComponent(data.job_id)}`);
                            pollData = await safeParseJson(pollRes, 'Could not check upload progress.');
                        } catch (pollErr) {
                            consecutiveErrors += 1;
                            if (consecutiveErrors <= 6) {
                                continue;
                            }
                            throw pollErr;
                        }

                        if (!pollRes.ok) {
                            if (pollRes.status >= 500 && consecutiveErrors < 6) {
                                consecutiveErrors += 1;
                                continue;
                            }
                            statusDiv.innerHTML = `<span style="color:#EF4444;">Upload error: ${escapeHtml(pollData.detail || 'Upload failed.')}</span>`;
                            if (fileInput) fileInput.value = '';
                            return;
                        }
                        consecutiveErrors = 0;
                        if (pollData.status === 'completed') {
                            data = pollData;
                            break;
                        }
                        if (pollData.status === 'failed') {
                            statusDiv.innerHTML = `<span style="color:#EF4444;">Upload error: ${escapeHtml(pollData.detail || 'Error processing uploaded dataset.')}</span>`;
                            if (fileInput) fileInput.value = '';
                            return;
                        }
                        if (Date.now() - startedAt > 420000) {
                            statusDiv.innerHTML = `<span style="color:#EF4444;">Upload processing is taking longer than expected. Check the History tab shortly.</span>`;
                            if (fileInput) fileInput.value = '';
                            return;
                        }
                    }
                }
                if (fileInput) fileInput.value = '';

                statusDiv.innerHTML = `
                    <div style="color:#10A37F; font-weight:600; margin-bottom:6px;">Dataset analyzed and archived successfully.</div>
                    <div style="color:var(--text-secondary); margin-bottom:14px;">
                        <strong>${safeName}</strong> — ${Number(data.metadata.cleaned_rows || 0).toLocaleString()} clean rows | £${Number(data.metadata.total_revenue || 0).toLocaleString()} revenue | ${Number(data.metadata.total_customers || 0).toLocaleString()} customers
                    </div>
                    <button type="button" id="btnGoDashboardAfterUpload" class="btn-primary" style="padding:8px 20px;">
                        View Dashboard Analysis
                    </button>
                `;

                const btnGoDash = document.getElementById('btnGoDashboardAfterUpload');
                if (btnGoDash) {
                    btnGoDash.addEventListener('click', () => {
                        const dashNav = document.querySelector('.sidebar .nav-item[data-tab="dashboard"]');
                        if (dashNav) dashNav.click();
                    });
                }

                showToast(`Dataset ${file.name} uploaded and analyzed.`);
                await loadDashboard();
                await loadAnalytics();
                loadDatasetHistory();
                loadCatalogProducts();
                loadPrediction();
                loadDbStatistics();

            } catch (ex) {
                if (fileInput) fileInput.value = '';
                statusDiv.innerHTML = `<span style="color:#EF4444;">Upload error: ${ex.message}</span>`;
            }
        }
    }

    // ========================================================
    // 6B. PROFILE MODALS HANDLERS (Edit Profile & Change Password)
    // ========================================================
    function initProfileHandlers() {
        let pendingAvatarDataUrl = null;

        const editModal = document.getElementById('editProfileModal');
        const btnOpenEdit = document.getElementById('btnOpenEditProfile');
        const btnCloseEdit = document.getElementById('btnCloseEditProfile');
        const btnCancelEdit = document.getElementById('btnCancelEditProfile');
        const editErr = document.getElementById('editProfileError');

        const pwModal = document.getElementById('changePasswordModal');
        const btnOpenPw = document.getElementById('btnOpenChangePassword');
        const btnClosePw = document.getElementById('btnCloseChangePassword');
        const btnCancelPw = document.getElementById('btnCancelChangePassword');
        const pwErr = document.getElementById('changePasswordError');

        const btnUploadPhoto = document.getElementById('btnUploadProfPhoto');
        const photoInput = document.getElementById('profPhotoInput');
        const editAvatarEl = document.getElementById('editProfAvatar');
        const btnSaveProfile = document.getElementById('btnSaveProfile');
        const btnSavePassword = document.getElementById('btnSavePassword');

        const closeEditModal = () => {
            if (editModal) editModal.style.display = 'none';
            pendingAvatarDataUrl = null;
            if (photoInput) photoInput.value = '';
            if (editErr) editErr.style.display = 'none';
        };

        const closePwModal = () => {
            if (pwModal) pwModal.style.display = 'none';
            if (pwErr) pwErr.style.display = 'none';
            ['profOldPassword', 'profNewPassword', 'profRepeatPassword'].forEach(id => {
                const el = document.getElementById(id);
                if (el) {
                    el.value = '';
                    el.type = 'password';
                }
            });
            document.querySelectorAll('#changePasswordModal .btn-toggle-pw').forEach(b => {
                b.innerHTML = `<i data-lucide="eye-off" style="width:16px; height:16px;"></i>`;
            });
            if (window.lucide) lucide.createIcons();
        };

        if (btnOpenEdit && editModal) {
            btnOpenEdit.addEventListener('click', () => {
                const userJson = localStorage.getItem('retail_ai_user');
                if (userJson) applyUserUI(JSON.parse(userJson));
                pendingAvatarDataUrl = null;
                if (photoInput) photoInput.value = '';
                if (editErr) editErr.style.display = 'none';
                editModal.style.display = 'flex';
            });
        }
        if (btnCloseEdit) btnCloseEdit.addEventListener('click', closeEditModal);
        if (btnCancelEdit) btnCancelEdit.addEventListener('click', closeEditModal);

        if (btnOpenPw && pwModal) {
            btnOpenPw.addEventListener('click', () => {
                closePwModal();
                pwModal.style.display = 'flex';
            });
        }
        if (btnClosePw) btnClosePw.addEventListener('click', closePwModal);
        if (btnCancelPw) btnCancelPw.addEventListener('click', closePwModal);

        if (btnUploadPhoto && photoInput) {
            btnUploadPhoto.addEventListener('click', () => photoInput.click());

            photoInput.addEventListener('change', () => {
                const file = photoInput.files && photoInput.files[0];
                if (!file) return;

                if (file.size > 2 * 1024 * 1024) {
                    showToast('Photo exceeds 2MB limit. Please choose a smaller image.', 'error');
                    photoInput.value = '';
                    return;
                }

                const reader = new FileReader();
                reader.onload = (ev) => {
                    pendingAvatarDataUrl = ev.target.result;
                    if (editAvatarEl) {
                        editAvatarEl.innerHTML = `<img src="${pendingAvatarDataUrl}" alt="Profile Photo" style="width:68px; height:68px; border-radius:50%; object-fit:cover; display:block;">`;
                    }
                };
                reader.readAsDataURL(file);
            });
        }

        // Password show/hide eye toggles
        document.querySelectorAll('.btn-toggle-pw').forEach(btn => {
            btn.addEventListener('click', () => {
                const targetId = btn.getAttribute('data-target');
                const input = document.getElementById(targetId);
                if (!input) return;

                const isPassword = input.type === 'password';
                input.type = isPassword ? 'text' : 'password';
                btn.innerHTML = `<i data-lucide="${isPassword ? 'eye' : 'eye-off'}" style="width:16px; height:16px;"></i>`;
                if (window.lucide) lucide.createIcons();
            });
        });

        // Save Edit Profile Popup
        if (btnSaveProfile) {
            btnSaveProfile.addEventListener('click', async () => {
                const token = localStorage.getItem('retail_ai_token');
                if (!token) {
                    showToast('Please sign in to save profile changes.', 'error');
                    return;
                }

                const getVal = (id) => {
                    const el = document.getElementById(id);
                    return el ? el.value.trim() : '';
                };

                const payload = {
                    first_name: getVal('profFirstName'),
                    last_name: getVal('profLastName'),
                    email: getVal('profEmailInput'),
                    phone: getVal('profPhone'),
                    default_language: getVal('profLanguage') || 'English',
                    direction: getVal('profDirection') || 'System Default',
                    facebook: getVal('profFacebook'),
                    linkedin: getVal('profLinkedin'),
                    skype: getVal('profSkype'),
                    email_signature: document.getElementById('profSignature') ? document.getElementById('profSignature').value : ''
                };
                if (pendingAvatarDataUrl) {
                    payload.avatar = pendingAvatarDataUrl;
                }

                btnSaveProfile.disabled = true;
                btnSaveProfile.textContent = 'Saving...';
                if (editErr) editErr.style.display = 'none';

                try {
                    const res = await authFetch('/api/profile', {
                        method: 'PUT',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    });
                    const data = await safeParseJson(res, 'Could not save profile changes.');

                    if (!res.ok) {
                        const errMsg = data.detail || 'Could not save profile changes.';
                        if (editErr) {
                            editErr.textContent = errMsg;
                            editErr.style.display = 'block';
                        }
                        return;
                    }

                    if (data.user) {
                        localStorage.setItem('retail_ai_user', JSON.stringify(data.user));
                        applyUserUI(data.user);
                    }
                    closeEditModal();
                    showToast('Profile details updated and saved.', 'success');
                } catch (err) {
                    if (editErr) {
                        editErr.textContent = `Error saving profile: ${err.message}`;
                        editErr.style.display = 'block';
                    }
                } finally {
                    btnSaveProfile.disabled = false;
                    btnSaveProfile.textContent = 'Save Changes';
                }
            });
        }

        // Save Change Password Popup
        if (btnSavePassword) {
            btnSavePassword.addEventListener('click', async () => {
                const token = localStorage.getItem('retail_ai_token');
                if (!token) {
                    showToast('Please sign in to change your password.', 'error');
                    return;
                }

                const old_password = document.getElementById('profOldPassword') ? document.getElementById('profOldPassword').value : '';
                const new_password = document.getElementById('profNewPassword') ? document.getElementById('profNewPassword').value : '';
                const repeat_password = document.getElementById('profRepeatPassword') ? document.getElementById('profRepeatPassword').value : '';

                if (pwErr) pwErr.style.display = 'none';

                if (!old_password || !new_password || !repeat_password) {
                    if (pwErr) {
                        pwErr.textContent = 'Please fill in Old password, New password, and Repeat New Password.';
                        pwErr.style.display = 'block';
                    }
                    return;
                }
                if (new_password !== repeat_password) {
                    if (pwErr) {
                        pwErr.textContent = 'New password and Repeat New Password do not match.';
                        pwErr.style.display = 'block';
                    }
                    return;
                }

                btnSavePassword.disabled = true;
                btnSavePassword.textContent = 'Updating...';

                try {
                    const res = await authFetch('/api/profile/password', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ old_password, new_password, repeat_password })
                    });
                    const data = await safeParseJson(res, 'Could not update password.');

                    if (!res.ok) {
                        if (pwErr) {
                            pwErr.textContent = data.detail || 'Could not update password.';
                            pwErr.style.display = 'block';
                        }
                        return;
                    }

                    closePwModal();
                    showToast('Password updated successfully.', 'success');
                } catch (err) {
                    if (pwErr) {
                        pwErr.textContent = `Error updating password: ${err.message}`;
                        pwErr.style.display = 'block';
                    }
                } finally {
                    btnSavePassword.disabled = false;
                    btnSavePassword.textContent = 'Update Password';
                }
            });
        }
    }

    // ========================================================
    // 7. DASHBOARD DATA LOADERS (KPIs, Charts, Analytics)
    // ========================================================
    async function loadDashboard() {
        if (!localStorage.getItem('retail_ai_token')) return;
        // 1. KPIs
        const kpiRes = await authFetch('/api/kpis');
        if (!kpiRes.ok) return;
        const kpiData = await kpiRes.json();

        const emptyBanner = document.getElementById('emptyDashboardBanner');
        if (emptyBanner) {
            emptyBanner.style.display = kpiData.has_dataset ? 'none' : 'flex';
        }

        document.getElementById('kpiRevenue').textContent = `£${kpiData.kpis.total_revenue.toLocaleString()}`;
        document.getElementById('kpiOrders').textContent = kpiData.kpis.total_orders.toLocaleString();
        document.getElementById('kpiCustomers').textContent = kpiData.kpis.total_customers.toLocaleString();
        document.getElementById('kpiProducts').textContent = kpiData.kpis.total_products.toLocaleString();
        document.getElementById('kpiAvgOrder').textContent = `£${kpiData.kpis.avg_order_value.toFixed(2)}`;

        // 2. Monthly Revenue Trend Line Chart
        const mRes = await authFetch('/api/charts/monthly-revenue');
        const mData = mRes.ok ? await mRes.json() : [];
        renderLineChart('chartMonthlyRevenue', mData.map(d => d.YearMonth), mData.map(d => d.Revenue), 'Monthly Revenue (£)', '#FFFFFF');

        // 3. Daily Sales Distribution Line Chart
        const dRes = await authFetch('/api/charts/daily-sales');
        const dData = dRes.ok ? await dRes.json() : [];
        renderLineChart('chartDailySales', dData.map(d => d.Date), dData.map(d => d.Revenue), 'Daily Revenue (£)', '#10A37F');

        // 4. Top 10 Products Bar Chart
        const tpRes = await authFetch('/api/charts/top-products');
        const tpData = tpRes.ok ? await tpRes.json() : [];
        renderBarChart('chartTopProducts', tpData.map(d => d.Product.substring(0, 18) + '...'), tpData.map(d => d.Revenue), 'Revenue (£)', '#B4B4B4');

        // 5. Top 10 Customers Bar Chart
        const tcRes = await authFetch('/api/charts/top-customers');
        const tcData = tcRes.ok ? await tcRes.json() : [];
        renderBarChart('chartTopCustomers', tcData.map(d => d.Customer), tcData.map(d => d.Revenue), 'Total Spend (£)', '#71717A');
    }

    async function loadAnalytics() {
        if (!localStorage.getItem('retail_ai_token')) return;
        // Weekday & Hourly Charts
        const whRes = await authFetch('/api/charts/weekday-hour');
        if (!whRes.ok) return;
        const whData = await whRes.json();
        renderBarChart('chartWeekdayRevenue', (whData.weekday || []).map(d => d.Weekday), (whData.weekday || []).map(d => d.Revenue), 'Revenue (£)', '#FFFFFF');
        renderLineChart('chartHourlyRevenue', (whData.hourly || []).map(d => d.Hour), (whData.hourly || []).map(d => d.Revenue), 'Revenue (£)', '#10A37F');

        // RFM Segment Breakdown
        const segRes = await authFetch('/api/segmentation');
        const segData = segRes.ok ? await segRes.json() : { summary: [] };

        const setPersonaCard = (cntId, spendId, count, totalSpend, subtitle) => {
            const cntEl = document.getElementById(cntId);
            const spendEl = document.getElementById(spendId);
            if (cntEl) cntEl.textContent = (count || 0).toLocaleString();
            if (spendEl) spendEl.innerHTML = `Spend: £${(totalSpend || 0).toLocaleString()}<br>${subtitle}`;
        };

        setPersonaCard('cntVIP', 'spendVIP', 0, 0, 'High-value repeat accounts');
        setPersonaCard('cntLoyal', 'spendLoyal', 0, 0, 'Regular repeat purchasing');
        setPersonaCard('cntRegular', 'spendRegular', 0, 0, 'Baseline purchasing patterns');
        setPersonaCard('cntRisk', 'spendRisk', 0, 0, 'High recency gap, re-engagement candidate');

        if (segData && Array.isArray(segData.summary)) {
            segData.summary.forEach(s => {
                const seg = (s.Segment || '').toLowerCase();
                if (seg.includes('vip')) {
                    setPersonaCard('cntVIP', 'spendVIP', s.count, s.total_spend, 'High-value repeat accounts');
                } else if (seg.includes('loyal')) {
                    setPersonaCard('cntLoyal', 'spendLoyal', s.count, s.total_spend, 'Regular repeat purchasing');
                } else if (seg.includes('regular')) {
                    setPersonaCard('cntRegular', 'spendRegular', s.count, s.total_spend, 'Baseline purchasing patterns');
                } else if (seg.includes('risk')) {
                    setPersonaCard('cntRisk', 'spendRisk', s.count, s.total_spend, 'High recency gap, re-engagement candidate');
                }
            });
        }

        // Summary Audit Table
        const sumRes = await authFetch('/api/summary');
        if (!sumRes.ok) return;
        const sumData = await sumRes.json();
        const tbody = document.querySelector('#summaryAuditTable tbody');
        if (tbody) {
            if (!sumData.has_dataset || !sumData.active_dataset) {
                tbody.innerHTML = '<tr><td colspan="2" style="text-align:center; color:var(--text-muted); padding:16px;">No active dataset uploaded yet. Upload a file to view schema audit details.</td></tr>';
            } else {
                tbody.innerHTML = `
                    <tr><td>Active Dataset Filename</td><td><strong>${escapeHtml(sumData.active_dataset.filename)}</strong></td></tr>
                    <tr><td>Cleaned Line Items</td><td>${Number(sumData.summary.num_rows || 0).toLocaleString()}</td></tr>
                    <tr><td>Catalog SKUs Count</td><td>${sumData.summary.unique_counts.Description ? Number(sumData.summary.unique_counts.Description).toLocaleString() : 'N/A'}</td></tr>
                    <tr><td>Unique Customer Accounts</td><td>${sumData.summary.unique_counts.CustomerID ? Number(sumData.summary.unique_counts.CustomerID).toLocaleString() : 'N/A'}</td></tr>
                    <tr><td>Data Engine</td><td><span class="pill pill-emerald">Enterprise Analytics Core</span></td></tr>
                `;
            }
        }
    }

    async function loadPrediction() {
        if (!localStorage.getItem('retail_ai_token')) return;
        const horizonEl = document.getElementById('forecastHorizon');
        const modelEl = document.getElementById('forecastModelSelect');
        const horizon = horizonEl ? horizonEl.value : 14;
        const modelType = modelEl ? modelEl.value : 'lstm';

        const res = await authFetch(`/api/forecast?days=${horizon}&model=${encodeURIComponent(modelType)}`);
        if (!res.ok) return;
        const data = await res.json();

        document.getElementById('rfMAE').textContent = `£${data.metrics.mae.toLocaleString()}`;
        document.getElementById('rfRMSE').textContent = `£${data.metrics.rmse.toLocaleString()}`;
        document.getElementById('rfR2').textContent = data.metrics.r2.toFixed(4);

        const shortModel = (data.model_type || modelType).toUpperCase();
        const titleEl = document.getElementById('forecastChartTitle');
        if (titleEl) {
            titleEl.innerHTML = `<i data-lucide="line-chart" style="width:16px; height:16px;"></i> Historical Daily Revenue vs ${shortModel} Neural Forecast`;
            if (window.lucide) lucide.createIcons();
        }

        const histLabels = (data.historical || []).map(d => d.Date);
        const histData = (data.historical || []).map(d => d.Revenue);
        const futLabels = (data.future || []).map(d => d.Date);
        const futData = (data.future || []).map(d => d.Predicted_Sales);

        renderForecastChart('chartForecast', histLabels, histData, futLabels, futData, `${shortModel} Neural Forecast (£)`);
    }

    async function loadCatalogProducts() {
        if (!localStorage.getItem('retail_ai_token')) return;
        const res = await authFetch('/api/products');
        if (!res.ok) return;
        const data = await res.json();
        const select = document.getElementById('recProductSelect');
        if (select) {
            select.innerHTML = '<option value="">Select a product to view market basket recommendations...</option>';
            (data.products || []).slice(0, 100).forEach(p => {
                const opt = document.createElement('option');
                opt.value = p;
                opt.textContent = p;
                select.appendChild(opt);
            });
        }
    }

    // ========================================================
    // 🤖 8. FLOATING CHATBOT WIDGET (Drawn in Sketch Bottom-Right)
    // ========================================================
    function initEventListeners() {
        const btnEmptyDashUpload = document.getElementById('btnEmptyDashUpload');
        if (btnEmptyDashUpload) {
            btnEmptyDashUpload.addEventListener('click', () => {
                const uploadNav = document.querySelector('.sidebar .nav-item[data-tab="upload"]');
                if (uploadNav) uploadNav.click();
            });
        }
        // Forecast Horizon Slider & Model Selector
        const horizonSlider = document.getElementById('forecastHorizon');
        if (horizonSlider) {
            horizonSlider.addEventListener('input', () => {
                document.getElementById('daysVal').textContent = horizonSlider.value;
                loadPrediction();
            });
        }

        const forecastModelSelect = document.getElementById('forecastModelSelect');
        if (forecastModelSelect) {
            forecastModelSelect.addEventListener('change', () => {
                loadPrediction();
            });
        }

        // History-Only Search Bar Listeners
        const historySearchInput = document.getElementById('historySearchInput');
        if (historySearchInput) {
            historySearchInput.addEventListener('input', () => {
                filterHistoryTable();
            });
        }

        const btnClearHistorySearch = document.getElementById('btnClearHistorySearch');
        if (btnClearHistorySearch && historySearchInput) {
            btnClearHistorySearch.addEventListener('click', () => {
                historySearchInput.value = '';
                filterHistoryTable();
                historySearchInput.focus();
            });
        }

        // Floating Chatbot Widget Toggle
        const floatTrigger = document.getElementById('btnToggleFloatChat');
        const floatWidget = document.getElementById('floatingChatWidget');
        const floatClose = document.getElementById('btnCloseFloatChat');

        if (floatTrigger && floatWidget) {
            floatTrigger.addEventListener('click', () => {
                floatWidget.style.display = floatWidget.style.display === 'none' ? 'flex' : 'none';
            });
            floatClose.addEventListener('click', () => {
                floatWidget.style.display = 'none';
            });

            document.getElementById('btnSendFloatChat').addEventListener('click', () => executeChatQuery('floatChatInput', 'floatChatHistory'));
            document.getElementById('floatChatInput').addEventListener('keypress', (e) => {
                if (e.key === 'Enter') executeChatQuery('floatChatInput', 'floatChatHistory');
            });

            document.querySelectorAll('.float-chip').forEach(btn => {
                btn.addEventListener('click', (e) => {
                    const prompt = e.currentTarget.getAttribute('data-prompt');
                    document.getElementById('floatChatInput').value = prompt;
                    executeChatQuery('floatChatInput', 'floatChatHistory');
                });
            });
        }
    }

    async function executeChatQuery(inputId, historyId) {
        const input = document.getElementById(inputId);
        const q = input.value.trim();
        if (!q) return;

        const history = document.getElementById(historyId);

        // User message
        const userDiv = document.createElement('div');
        userDiv.className = 'chat-msg chat-user';
        userDiv.textContent = q;
        history.appendChild(userDiv);
        input.value = '';
        history.scrollTop = history.scrollHeight;

        // Assistant loading indicator
        const botDiv = document.createElement('div');
        botDiv.className = 'chat-msg chat-assistant';
        botDiv.innerHTML = '<span style="color:var(--text-muted);">Querying dataset index and computing metrics...</span>';
        history.appendChild(botDiv);
        history.scrollTop = history.scrollHeight;

        const userJson = localStorage.getItem('retail_ai_user');
        const currentUser = userJson ? JSON.parse(userJson).username : 'retail_user';

        try {
            const res = await authFetch('/api/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({query: q, username: currentUser})
            });
            if (!res.ok) {
                botDiv.innerHTML = '<span style="color:#EF4444;">Please sign in again to query your assistant.</span>';
                return;
            }
            const data = await res.json();
            
            // Format Markdown text to HTML safely
            let formattedText = formatChatResponse(data.response);
            
            // If cross-sell recommendations returned, embed interactive list
            if (data.recommendations && data.recommendations.length > 0) {
                formattedText += `<br><br><strong style="color:var(--text-primary);">Recommended Cross-Sell Items:</strong><ul style="margin-top:6px; padding-left:18px;">`;
                data.recommendations.forEach(r => {
                    formattedText += `<li style="color:#60A5FA; margin-bottom:4px;"><strong>${escapeHtml(r)}</strong></li>`;
                });
                formattedText += `</ul>`;
            }

            botDiv.innerHTML = formattedText;
            history.scrollTop = history.scrollHeight;
        } catch (ex) {
            botDiv.innerHTML = `<span style="color:#EF4444;">Error querying assistant: ${ex.message}</span>`;
            history.scrollTop = history.scrollHeight;
        }
    }

    function formatChatResponse(text) {
        if (!text) return '';
        const escaped = text
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
        return escaped
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/\*(.*?)\*/g, '<em>$1</em>')
            .replace(/^- (.*?)(?=\n|$)/gm, '<div style="margin:3px 0 3px 8px;">• $1</div>')
            .replace(/^• (.*?)(?=\n|$)/gm, '<div style="margin:3px 0 3px 8px;">• $1</div>')
            .replace(/\n\n/g, '<br><br>')
            .replace(/\n/g, '<br>');
    }

    // ========================================================
    // 🎨 9. CHART RENDERING HELPERS (Chart.js)
    // ========================================================
    function renderLineChart(canvasId, labels, data, label, color) {
        if (charts[canvasId]) charts[canvasId].destroy();
        const ctx = document.getElementById(canvasId).getContext('2d');
        charts[canvasId] = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [{
                    label: label,
                    data: data,
                    borderColor: color,
                    backgroundColor: color + '22',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.3,
                    pointRadius: 2
                }]
            },
            options: getDarkChartOptions()
        });
    }

    function renderBarChart(canvasId, labels, data, label, color) {
        if (charts[canvasId]) charts[canvasId].destroy();
        const ctx = document.getElementById(canvasId).getContext('2d');
        charts[canvasId] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: label,
                    data: data,
                    backgroundColor: color,
                    borderRadius: 6
                }]
            },
            options: getDarkChartOptions()
        });
    }

    function renderDoughnutChart(canvasId, labels, data) {
        if (charts[canvasId]) charts[canvasId].destroy();
        const ctx = document.getElementById(canvasId).getContext('2d');
        charts[canvasId] = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: data,
                    backgroundColor: ['#10A37F', '#FFFFFF', '#B4B4B4', '#71717A', '#52525B', '#3F3F46', '#27272A', '#D97706', '#EF4444', '#10A37F']
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'right', labels: { color: '#B4B4B4' } }
                }
            }
        });
    }

    function renderForecastChart(canvasId, histLabels, histData, futLabels, futData, forecastLabel = 'LSTM Neural Forecast (£)') {
        if (charts[canvasId]) charts[canvasId].destroy();
        const ctx = document.getElementById(canvasId).getContext('2d');

        if (!histLabels.length && !futLabels.length) {
            charts[canvasId] = new Chart(ctx, {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'Historical Daily Revenue (£)', data: [], borderColor: '#FFFFFF', borderWidth: 2 },
                        { label: forecastLabel, data: [], borderColor: '#10A37F', borderDash: [5, 5], borderWidth: 3 }
                    ]
                },
                options: getDarkChartOptions()
            });
            return;
        }

        const combinedLabels = [...histLabels, ...futLabels];
        const histSeries = [...histData, ...Array(futLabels.length).fill(null)];
        const futSeries = histData.length > 0
            ? [...Array(histLabels.length - 1).fill(null), histData[histData.length - 1], ...futData]
            : [...futData];

        charts[canvasId] = new Chart(ctx, {
            type: 'line',
            data: {
                labels: combinedLabels,
                datasets: [
                    { label: 'Historical Daily Revenue (£)', data: histSeries, borderColor: '#FFFFFF', borderWidth: 2, fill: false, tension: 0.2 },
                    { label: forecastLabel, data: futSeries, borderColor: '#10A37F', borderDash: [5, 5], borderWidth: 3, fill: false, tension: 0.2 }
                ]
            },
            options: getDarkChartOptions()
        });
    }

    function getDarkChartOptions() {
        return {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { color: '#B4B4B4' } } },
            scales: {
                x: { ticks: { color: '#8E8EA0' }, grid: { color: '#2F2F2F' } },
                y: { ticks: { color: '#8E8EA0' }, grid: { color: '#2F2F2F' } }
            }
        };
    }

    function debounce(func, wait) {
        let timeout;
        return function(...args) {
            clearTimeout(timeout);
            timeout = setTimeout(() => func.apply(this, args), wait);
        };
    }
});
