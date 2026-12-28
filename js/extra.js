document.querySelectorAll('.zoom').forEach(item => {
    item.addEventListener('click', function () {
        this.classList.toggle('image-zoom-large');
    })
});

// Material replaces the article and sidebars during instant navigation.
document$.subscribe(() => {
    document.querySelectorAll('.reading-toggle').forEach(button => button.remove());
    const title = document.querySelector('.md-header__title');
    for (const [side, label, x] of [['secondary', '右侧目录', 16], ['primary', '左侧导航', 8]]) {
        const panel = document.querySelector('.md-sidebar--' + side);
        if (!title || !panel || panel.hidden || !panel.querySelector('a[href]')) continue;

        const key = 'note-sidebar-' + side;
        panel.id ||= key;
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'md-header__button md-icon reading-toggle reading-toggle--' + side;
        button.setAttribute('aria-controls', panel.id);
        button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">
            <g fill="none" stroke="currentColor" stroke-width="1.8">
                <rect x="2.5" y="4" width="19" height="16" rx="2"/>
                <path d="M${x} 4v16"/>
            </g>
            <rect class="reading-pane" x="${x === 8 ? 3 : 16}" y="5" width="5" height="14"/>
        </svg>`;

        function render(collapsed) {
            panel.classList.toggle('reading-collapsed', collapsed);
            button.setAttribute('aria-expanded', String(!collapsed));
            button.title = (collapsed ? '展开' : '收起') + label;
            button.setAttribute('aria-label', button.title);
        }

        let collapsed = false;
        try { collapsed = localStorage.getItem(key) === '1'; } catch {}
        render(collapsed);
        button.onclick = () => {
            collapsed = !collapsed;
            render(collapsed);
            try { localStorage.setItem(key, collapsed ? '1' : '0'); } catch {}
        };
        title.after(button);
    }
});
