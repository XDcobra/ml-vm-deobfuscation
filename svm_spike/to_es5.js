// usage: node to_es5.js in.js out.js  (babel 6, preset es2015 — same as svm/client dev build)
const babel = require(process.env.SVM_COMPILER_DIR + '/node_modules/babel-core');
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const out = babel.transform(src, {babelrc: false, presets: [require(process.env.SVM_COMPILER_DIR + '/node_modules/babel-preset-es2015')]});
fs.writeFileSync(process.argv[3], out.code);
