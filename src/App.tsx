import { useEffect, useState } from 'react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Footer } from './components/Footer';
import { Navbar } from './components/Navbar';
import { AboutPage } from './pages/AboutPage';
import { DatasetCollectionPage } from './pages/DatasetCollectionPage';
import { HomePage } from './pages/HomePage';
import { LearningLibraryPage } from './pages/LearningLibraryPage';
import { LiveTranslatorPage } from './pages/LiveTranslatorPage';
import { ResearchDashboardPage } from './pages/ResearchDashboardPage';
import { TeamPage } from './pages/TeamPage';
import type { PageId } from './types/isl';

const VALID_PAGES: PageId[] = [
  'home',
  'translator',
  'dataset',
  'research',
  'library',
  'about',
  'team',
];

function readInitialPageFromHash(): PageId {
  if (typeof window === 'undefined') return 'home';
  const hash = window.location.hash.replace('#', '') as PageId;
  return VALID_PAGES.includes(hash) ? hash : 'home';
}

export default function App() {
  const [currentPage, setCurrentPage] = useState<PageId>(readInitialPageFromHash);

  const handleNavigate = (page: PageId) => {
    setCurrentPage(page);
    if (typeof window !== 'undefined') {
      const nextHash = page === 'home' ? '' : `#${page}`;
      if (window.location.hash !== nextHash) {
        window.history.replaceState(null, '', nextHash || window.location.pathname);
      }
    }
  };

  useEffect(() => {
    const onHashChange = () => {
      setCurrentPage(readInitialPageFromHash());
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const renderPage = () => {
    switch (currentPage) {
      case 'translator':
        return <LiveTranslatorPage />;
      case 'dataset':
        return <DatasetCollectionPage />;
      case 'research':
        return <ResearchDashboardPage />;
      case 'library':
        return <LearningLibraryPage />;
      case 'about':
        return <AboutPage onNavigate={handleNavigate} />;
      case 'team':
        return <TeamPage />;
      case 'home':
      default:
        return <HomePage onNavigate={handleNavigate} />;
    }
  };

  return (
    <ErrorBoundary>
      <MotionConfig reducedMotion="user">
        <div className="min-h-screen flex flex-col navy-cyan-backdrop text-slate-100">
          <a
            href="#main-content"
            className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:px-4 focus:py-2 focus:rounded-lg focus:bg-cyan-400 focus:text-slate-950 focus:font-semibold"
          >
            Skip to main content
          </a>

          <Navbar currentPage={currentPage} onNavigate={handleNavigate} />

          <main id="main-content" className="flex-1">
            <AnimatePresence mode="wait">
              <motion.div
                key={currentPage}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.18, ease: [0.16, 1, 0.3, 1] }}
              >
                {renderPage()}
              </motion.div>
            </AnimatePresence>
          </main>

          <Footer onNavigate={handleNavigate} />
        </div>
      </MotionConfig>
    </ErrorBoundary>
  );
}
