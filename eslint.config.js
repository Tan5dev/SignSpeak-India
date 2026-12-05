import firebaseRulesPlugin from '@firebase/eslint-plugin-security-rules';

export default [
  {
    ignores: ['dist/**/*', 'node_modules/**/*', 'ml_pipeline/**/*'],
  },
  firebaseRulesPlugin.configs['flat/recommended'],
];
