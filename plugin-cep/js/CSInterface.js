/* Minimal CSInterface bridge used by this panel. Adobe injects __adobe_cep__. */
(function (global) {
  function CSInterface() {}
  CSInterface.prototype.evalScript = function (script, callback) {
    if (!global.__adobe_cep__) {
      callback("__AUTO_PATH_CEP_UNAVAILABLE__");
      return;
    }
    global.__adobe_cep__.evalScript(script, callback);
  };
  global.CSInterface = CSInterface;
})(this);
