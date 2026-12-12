function fibIter(n) {
  var a = 0; var b = 1;
  for (var i = 0; i < n; i++) { var t = a + b; a = b; b = t; }
  return a;
}
var IN = [0,1,2,3,5,8,13,21,34,50,70,78];
for (var k = 0; k < IN.length; k++) console.log(fibIter(IN[k]));
