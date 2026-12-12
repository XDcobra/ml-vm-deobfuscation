function gcd(a, b) {
  while (b !== 0) { var t = a % b; a = b; b = t; }
  return a;
}
var IN = [[0,0],[0,7],[7,0],[1,1],[48,36],[100,75],[17,5],[1071,462],[270,192],[89,55],[1000000,999983],[123456,7890]];
for (var k = 0; k < IN.length; k++) console.log(gcd(IN[k][0], IN[k][1]));
