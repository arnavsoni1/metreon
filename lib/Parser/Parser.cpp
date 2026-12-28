#include "metreon/Parser/Parser.h"

#include "metreon/Basic/Diagnostic.h"

#include <utility>

namespace metreon::parser {

Parser::Parser(std::string_view source) : lexer_(source), current_(lexer_.next()) {}

ast::Module Parser::parseModule() {
  ast::Module module;
  while (current_.kind != lexer::TokenKind::EndOfFile) {
    if (current_.kind == lexer::TokenKind::Identifier && current_.text == "protocol") {
      module.protocols.push_back(parseProtocolDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::Identifier && current_.text == "pipeline") {
      module.pipelines.push_back(parsePipelineDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::Identifier && current_.text == "effect") {
      module.effects.push_back(parseEffectDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::Identifier && current_.text == "handler") {
      module.handlers.push_back(parseHandlerDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::Identifier && current_.text == "type") {
      module.typeAliases.push_back(parseTypeAliasDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::KeywordContext) {
      module.contexts.push_back(parseContextDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::KeywordResource) {
      module.resources.push_back(parseResourceDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::Identifier && current_.text == "pool") {
      module.resourcePools.push_back(parseResourcePoolDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::KeywordKernel) {
      module.kernels.push_back(parseCallableDeclaration(true));
      continue;
    }
    if (current_.kind == lexer::TokenKind::KeywordProcedure) {
      module.procedures.push_back(parseCallableDeclaration(false));
      continue;
    }
    fail("parse.expected_declaration",
         "expected a context, resource, kernel, procedure, protocol, or pipeline declaration, found " +
             std::string(lexer::tokenKindName(current_.kind)));
  }
  return module;
}

ast::CallableDeclaration Parser::parseCallableDeclaration(bool isKernel) {
  ast::CallableDeclaration declaration;
  declaration.location = current_.location;
  advance();
  declaration.name = parseQualifiedName();
  expect(lexer::TokenKind::LeftParen, "`(` after the callable name");
  declaration.parameters = parseTransitionParameters();
  expect(lexer::TokenKind::RightParen, "`)` after parameters");
  if (isKernel) {
    declaration.resultType.reference.name.components = {"void"};
    declaration.resultType.location = declaration.location;
  } else {
    expect(lexer::TokenKind::Arrow, "`->` before the procedure return type");
    declaration.resultType = parseValueType();
  }
  if (consume(lexer::TokenKind::Bang)) {
    declaration.effects = parseEffectSet();
  }
  parseWhereClauses(declaration.allowsClauses, declaration.outlivesClauses);
  if (isKernel) {
    while (current_.kind == lexer::TokenKind::Identifier &&
           (current_.text == "grid" || current_.text == "semantics" ||
            current_.text == "window")) {
      if (!declaration.tpuSchedule) {
        declaration.tpuSchedule = ast::TPUKernelSchedule{};
        declaration.tpuSchedule->location = current_.location;
      }
      const std::string clause = current_.text;
      advance();
      expect(lexer::TokenKind::LeftParen, "`(` after `" + clause + "`");
      if (clause == "grid") {
        while (current_.kind != lexer::TokenKind::RightParen) {
          const lexer::Token dim = expect(lexer::TokenKind::IntegerLiteral,
                                          "a positive integer grid dimension");
          declaration.tpuSchedule->iterationBounds.push_back(std::stoll(dim.text));
          if (!consume(lexer::TokenKind::Comma)) break;
        }
      } else if (clause == "semantics") {
        while (current_.kind != lexer::TokenKind::RightParen) {
          const lexer::Token sem = expect(lexer::TokenKind::Identifier,
                                          "`parallel` or `arbitrary`");
          declaration.tpuSchedule->dimensionSemantics.push_back(sem.text);
          if (!consume(lexer::TokenKind::Comma)) break;
        }
      } else if (clause == "window") {
        while (current_.kind != lexer::TokenKind::RightParen) {
          const lexer::Token argName =
              expect(lexer::TokenKind::Identifier, "a kernel parameter name");
          expect(lexer::TokenKind::Colon, "`:` after window parameter name");
          expect(lexer::TokenKind::LeftBracket, "`[` before window tile shape");
          std::string spec = argName.text + ":[";
          bool firstDim = true;
          while (current_.kind != lexer::TokenKind::RightBracket) {
            if (!firstDim) spec += ",";
            firstDim = false;
            const lexer::Token dim = expect(
                lexer::TokenKind::IntegerLiteral,
                "an integer tile dimension in window spec");
            spec += dim.text;
            if (!consume(lexer::TokenKind::Comma)) break;
          }
          expect(lexer::TokenKind::RightBracket, "`]` after window tile shape");
          spec += "]";
          declaration.tpuSchedule->windowParams.push_back(std::move(spec));
          if (!consume(lexer::TokenKind::Comma)) break;
        }
      }
      expect(lexer::TokenKind::RightParen, "`)` after `" + clause + "` clause");
    }
  }
  declaration.body = parseBlock();
  consume(lexer::TokenKind::Semicolon);
  return declaration;
}

ast::Statement Parser::parseBlock() {
  ast::Statement block;
  block.kind = ast::StatementKind::Block;
  block.location = expect(lexer::TokenKind::LeftBrace, "`{` before a block").location;
  while (current_.kind != lexer::TokenKind::RightBrace) {
    if (current_.kind == lexer::TokenKind::EndOfFile) {
      fail("parse.unterminated_block", "expected `}` before the end of a block");
    }
    block.statements.push_back(parseStatement());
  }
  advance();
  return block;
}

ast::Statement Parser::parseStatement() {
  if (current_.kind == lexer::TokenKind::KeywordIf) return parseIf();
  if (current_.kind == lexer::TokenKind::KeywordLoop ||
      current_.kind == lexer::TokenKind::KeywordFor ||
      current_.kind == lexer::TokenKind::KeywordWhile ||
      current_.kind == lexer::TokenKind::KeywordUntil) return parseLoop();
  if (current_.kind == lexer::TokenKind::LeftBrace) {
    return parseBlock();
  }
  ast::Statement statement;
  statement.location = current_.location;
  if (current_.kind == lexer::TokenKind::KeywordBreak ||
      current_.kind == lexer::TokenKind::KeywordContinue) {
    statement.kind = current_.kind == lexer::TokenKind::KeywordBreak
        ? ast::StatementKind::Break : ast::StatementKind::Continue;
    advance();
    expect(lexer::TokenKind::Semicolon, "`;` after loop control");
    return statement;
  }
  if (consume(lexer::TokenKind::KeywordReturn)) {
    if (current_.kind == lexer::TokenKind::Identifier && current_.text == "handle") {
      return parseHandleStatement(/*isReturnHandle=*/true);
    }
    statement.kind = ast::StatementKind::Return;
    if (current_.kind != lexer::TokenKind::Semicolon) {
      statement.expression = parseExpression();
    }
    expect(lexer::TokenKind::Semicolon, "`;` after return");
    return statement;
  }
  if (current_.kind == lexer::TokenKind::Identifier && current_.text == "handle") {
    return parseHandleStatement(/*isReturnHandle=*/false);
  }
  if (current_.kind == lexer::TokenKind::Identifier && current_.text == "perform") {
    statement.kind = ast::StatementKind::Call;
    statement.expression = parsePerformExpression();
    expect(lexer::TokenKind::Semicolon, "`;` after perform statement");
    return statement;
  }
  if (current_.kind == lexer::TokenKind::KeywordResource ||
      current_.kind == lexer::TokenKind::KeywordAccumulator) {
    ast::QualifiedName ns;
    ns.location = current_.location;
    ns.components.push_back(current_.text);
    advance();
    while (consume(lexer::TokenKind::ColonColon)) {
      ns.components.push_back(
          expect(lexer::TokenKind::Identifier, "an identifier after `::`").text);
    }
    statement.kind = ast::StatementKind::Call;
    statement.expression = parseNamedExpression(std::move(ns));
    expect(lexer::TokenKind::Semicolon, "`;` after a call");
    return statement;
  }

  const bool isConstant = consume(lexer::TokenKind::KeywordConst);
  ast::ValueType type;
  type.location = current_.location;
  const bool isOwned = consume(lexer::TokenKind::KeywordOwn);
  if (isOwned) {
    type.ownership = ast::OwnershipQualifier::Own;
    type.lifetime = parseOptionalLifetimeArg();
  } else {
    type.ownership = ast::OwnershipQualifier::None;
  }
  ast::QualifiedName name = parseQualifiedName();
  if (!isConstant && !isOwned && name.components.size() == 1 &&
      name.components.front() == "lifetime" &&
      current_.kind == lexer::TokenKind::At) {
    advance();
    const lexer::Token life =
        expect(lexer::TokenKind::Identifier, "a lifetime name after `@`");
    statement.kind = ast::StatementKind::LifetimeScope;
    statement.lifetimeName = life.text;
    statement.autoAwait = false;
    statement.statements.push_back(parseBlock());
    return statement;
  }
  if (!isConstant && !isOwned && name.str() == "gpu::scope" &&
      current_.kind == lexer::TokenKind::LeftParen) {
    advance(); // consume `(`
    statement.expression = parseExpression();
    expect(lexer::TokenKind::RightParen, "`)` after `gpu::scope` context argument");
    expect(lexer::TokenKind::At, "`@name` lifetime identifier after `gpu::scope(@cx)`");
    const lexer::Token life =
        expect(lexer::TokenKind::Identifier, "a lifetime name after `@`");
    statement.kind = ast::StatementKind::LifetimeScope;
    statement.lifetimeName = life.text;
    statement.autoAwait = true;
    statement.statements.push_back(parseBlock());
    return statement;
  }
  if (!isConstant && !isOwned && consume(lexer::TokenKind::Equal)) {
    statement.kind = ast::StatementKind::Assignment;
    statement.variable.name = name.str();
    statement.expression = parseExpression();
    expect(lexer::TokenKind::Semicolon, "`;` after assignment");
    return statement;
  }
  if (!isConstant && !isOwned && current_.kind == lexer::TokenKind::LeftParen) {
    const bool isBorrowWord =
        name.components.size() == 1 &&
        (name.components.front() == "view" ||
         name.components.front() == "mut_view");
    if (isBorrowWord) {
      advance(); // consume `(`
      if (consume(lexer::TokenKind::At)) {
        const lexer::Token life = expect(
            lexer::TokenKind::Identifier,
            "a lifetime identifier after `@` in `" + name.components.front() +
                "(@life)`");
        expect(lexer::TokenKind::RightParen,
               "`)` after lifetime qualifier");
        type.ownership = name.components.front() == "view"
                             ? ast::OwnershipQualifier::View
                             : ast::OwnershipQualifier::MutView;
        type.lifetime = life.text;
        type.reference = parseTypeReference();
        statement.kind = ast::StatementKind::Variable;
        statement.variable =
            parseVariableDeclaration(std::move(type), isConstant);
        return statement;
      }
      // Otherwise it's a call statement `view(arg)` / `mut_view(arg)`.
      ast::Expression callExpr;
      callExpr.location = name.location;
      callExpr.name = std::move(name);
      callExpr.kind = ast::ExpressionKind::Call;
      while (current_.kind != lexer::TokenKind::RightParen) {
        callExpr.arguments.push_back(parseExpression());
        if (!consume(lexer::TokenKind::Comma) &&
            !consume(lexer::TokenKind::Semicolon)) {
          break;
        }
      }
      expect(lexer::TokenKind::RightParen, "`)` after call arguments");
      statement.kind = ast::StatementKind::Call;
      statement.expression = std::move(callExpr);
      expect(lexer::TokenKind::Semicolon, "`;` after a call");
      return statement;
    }
    statement.kind = ast::StatementKind::Call;
    statement.expression = parseNamedExpression(std::move(name));
    expect(lexer::TokenKind::Semicolon, "`;` after a call");
  } else if (!isConstant && !isOwned && current_.kind == lexer::TokenKind::Less) {
    std::vector<ast::TypeReference> callTypeArgs;
    if (tryParseCallTypeArguments(callTypeArgs)) {
      ast::Expression callExpr;
      callExpr.location = name.location;
      callExpr.name = std::move(name);
      callExpr.typeArguments = std::move(callTypeArgs);
      callExpr.kind = ast::ExpressionKind::Call;
      expect(lexer::TokenKind::LeftParen, "`(` after call type arguments");
      while (current_.kind != lexer::TokenKind::RightParen) {
        callExpr.arguments.push_back(parseExpression());
        if (!consume(lexer::TokenKind::Comma) && !consume(lexer::TokenKind::Semicolon)) {
          break;
        }
      }
      expect(lexer::TokenKind::RightParen, "`)` after call arguments");
      statement.kind = ast::StatementKind::Call;
      statement.expression = std::move(callExpr);
      expect(lexer::TokenKind::Semicolon, "`;` after a call");
    } else {
      type.reference = parseTypeReference(std::move(name));
      statement.kind = ast::StatementKind::Variable;
      statement.variable = parseVariableDeclaration(std::move(type), isConstant);
    }
  } else {
    type.reference = parseTypeReference(std::move(name));
    statement.kind = ast::StatementKind::Variable;
    statement.variable = parseVariableDeclaration(std::move(type), isConstant);
  }
  return statement;
}

ast::VariableDeclaration Parser::parseVariableDeclaration(ast::ValueType type,
                                                         bool isConstant) {
  ast::VariableDeclaration declaration;
  declaration.type = std::move(type);
  declaration.isConstant = isConstant;
  const lexer::Token name =
      expect(lexer::TokenKind::Identifier, "a variable name after its type");
  declaration.name = name.text;
  declaration.location = name.location;
  if (consume(lexer::TokenKind::Equal)) {
    declaration.initializer = parseExpression();
  }
  expect(lexer::TokenKind::Semicolon, "`;` after the variable declaration");
  return declaration;
}

ast::Statement Parser::parseIf() {
  ast::Statement statement;
  statement.kind = ast::StatementKind::If;
  statement.location = expect(lexer::TokenKind::KeywordIf, "if").location;
  expect(lexer::TokenKind::LeftParen, "`(` before an if condition");
  statement.expression = parseExpression();
  expect(lexer::TokenKind::RightParen, "`)` after an if condition");
  statement.statements.push_back(parseBlock());
  if (consume(lexer::TokenKind::KeywordElse)) {
    statement.alternative.push_back(current_.kind == lexer::TokenKind::KeywordIf
        ? parseIf() : parseBlock());
  }
  return statement;
}

ast::QualifiedName Parser::parseLoopContext(bool plain) {
  expect(plain ? lexer::TokenKind::LeftParen : lexer::TokenKind::Less,
         plain ? "`(` before loop context" : "`<` before loop context");
  expect(lexer::TokenKind::At, "`@cx` before loop context");
  auto name = expect(lexer::TokenKind::Identifier, "cx");
  if (name.text != "cx") fail("parse.loop_context_parameter", "loop context annotation must use @cx");
  expect(lexer::TokenKind::Colon, "`:` after @cx");
  auto context = parseQualifiedName();
  expect(plain ? lexer::TokenKind::RightParen : lexer::TokenKind::Greater,
         plain ? "`)` after loop context" : "`>` after loop context");
  return context;
}

ast::Statement Parser::parseLoop() {
  ast::Statement statement;
  statement.location = current_.location;
  const auto token = current_.kind;
  advance();
  statement.kind = token == lexer::TokenKind::KeywordLoop ? ast::StatementKind::Loop
      : token == lexer::TokenKind::KeywordFor ? ast::StatementKind::For
      : token == lexer::TokenKind::KeywordWhile ? ast::StatementKind::While : ast::StatementKind::Until;
  statement.loopContext = parseLoopContext(statement.kind == ast::StatementKind::Loop);
  if (statement.kind == ast::StatementKind::For) {
    expect(lexer::TokenKind::LeftParen, "`(` before iteration variable");
    statement.variable.type = parseValueType();
    auto name = expect(lexer::TokenKind::Identifier, "iteration variable name");
    statement.variable.name = name.text;
    statement.variable.location = name.location;
    expect(lexer::TokenKind::RightParen, "`)` after iteration variable");
    expectWord("in");
    statement.expression = parseExpression();
  } else if (statement.kind != ast::StatementKind::Loop) {
    expect(lexer::TokenKind::LeftParen, "`(` before loop condition");
    statement.expression = parseExpression();
    if (statement.kind == ast::StatementKind::Until) {
      expect(lexer::TokenKind::KeywordIs, "`is true` or `is false` after until condition");
      statement.stopValue = expect(lexer::TokenKind::BooleanLiteral, "Boolean stop value").text == "true";
    }
    expect(lexer::TokenKind::RightParen, "`)` after loop condition");
  }
  statement.statements.push_back(parseBlock());
  return statement;
}

namespace {
int precedence(lexer::TokenKind token) {
  using K = lexer::TokenKind;
  switch (token) {
  case K::DotDot: return 1;
  case K::OrOr: return 2;
  case K::AndAnd: return 3;
  case K::EqualEqual: case K::BangEqual: return 4;
  case K::Less: case K::Greater: case K::LessEqual: case K::GreaterEqual: return 5;
  case K::Plus: case K::Minus: return 6;
  case K::Star: case K::Slash: case K::Percent: return 7;
  default: return -1;
  }
}
} // namespace

ast::Expression Parser::parseExpression() { return parseBinary(0); }

ast::Expression Parser::parseBinary(int minimumPrecedence) {
  auto left = parseUnary();
  while (precedence(current_.kind) >= minimumPrecedence) {
    auto token = current_;
    advance();
    ast::Expression expression;
    expression.kind = token.kind == lexer::TokenKind::DotDot ? ast::ExpressionKind::Range : ast::ExpressionKind::Binary;
    expression.location = token.location;
    expression.op = token.text;
    expression.arguments.push_back(std::move(left));
    expression.arguments.push_back(parseBinary(precedence(token.kind) + 1));
    left = std::move(expression);
  }
  return left;
}

ast::Expression Parser::parseUnary() {
  if (current_.kind != lexer::TokenKind::Bang && current_.kind != lexer::TokenKind::Minus &&
      current_.kind != lexer::TokenKind::Plus) return parsePrimary();
  auto token = current_;
  advance();
  auto operand = parseUnary();
  if (token.kind == lexer::TokenKind::Minus && operand.kind == ast::ExpressionKind::Literal &&
      operand.literal.kind == ast::LiteralKind::Boolean)
    fail("parse.invalid_signed_literal", "a Boolean literal cannot have a minus sign");
  if (token.kind == lexer::TokenKind::Minus && operand.kind == ast::ExpressionKind::Literal &&
      operand.literal.kind != ast::LiteralKind::Boolean) {
    auto &value = operand.literal.value;
    value = value.starts_with('-') ? value.substr(1) : "-" + value;
    operand.location = operand.literal.location = token.location;
    return operand;
  }
  ast::Expression expression;
  expression.kind = ast::ExpressionKind::Unary;
  expression.location = token.location;
  expression.op = token.text;
  expression.arguments.push_back(std::move(operand));
  return expression;
}

ast::Expression Parser::parsePrimary() {
  if (consume(lexer::TokenKind::LeftParen)) {
    auto expression = parseExpression();
    expect(lexer::TokenKind::RightParen, "`)` after expression");
    return expression;
  }
  ast::Expression expression;
  expression.location = current_.location;
  if (consume(lexer::TokenKind::At)) {
    expression.kind = ast::ExpressionKind::ContextReference;
    expression.name = parseQualifiedName();
    return expression;
  }
  if (current_.kind == lexer::TokenKind::Identifier && current_.text == "perform") {
    return parsePerformExpression();
  }
  if (current_.kind == lexer::TokenKind::KeywordResource ||
      current_.kind == lexer::TokenKind::KeywordAccumulator) {
    ast::QualifiedName ns;
    ns.location = current_.location;
    ns.components.push_back(current_.text);
    advance();
    while (consume(lexer::TokenKind::ColonColon)) {
      ns.components.push_back(
          expect(lexer::TokenKind::Identifier, "an identifier after `::`").text);
    }
    return parseNamedExpression(std::move(ns));
  }
  if (current_.kind == lexer::TokenKind::Identifier && current_.text != "infinity") {
    return parseNamedExpression(parseQualifiedName());
  }
  expression.literal = parseLiteralInitializer();
  return expression;
}

bool Parser::tryParseCallTypeArguments(std::vector<ast::TypeReference> &out) {
  if (current_.kind != lexer::TokenKind::Less) return false;
  const auto savedLexer = lexer_;
  const auto savedToken = current_;
  try {
    advance(); // consume `<`
    if (current_.kind == lexer::TokenKind::Greater ||
        current_.kind == lexer::TokenKind::At) {
      lexer_ = savedLexer;
      current_ = savedToken;
      return false;
    }
    std::vector<ast::TypeReference> parsed;
    while (true) {
      parsed.push_back(parseTypeReference());
      if (!consume(lexer::TokenKind::Comma)) break;
    }
    if (current_.kind != lexer::TokenKind::Greater) {
      lexer_ = savedLexer;
      current_ = savedToken;
      return false;
    }
    advance(); // consume `>`
    if (current_.kind != lexer::TokenKind::LeftParen) {
      lexer_ = savedLexer;
      current_ = savedToken;
      return false;
    }
    out = std::move(parsed);
    return true;
  } catch (const DiagnosticError &) {
    lexer_ = savedLexer;
    current_ = savedToken;
    return false;
  }
}

ast::Expression Parser::parseNamedExpression(ast::QualifiedName name) {
  ast::Expression expression;
  expression.location = name.location;
  expression.name = std::move(name);
  expression.kind = ast::ExpressionKind::Reference;
  std::vector<ast::TypeReference> typeArgs;
  const bool hasTypeArgs = tryParseCallTypeArguments(typeArgs);
  if (hasTypeArgs) {
    expression.typeArguments = std::move(typeArgs);
  }
  if (consume(lexer::TokenKind::LeftParen)) {
    expression.kind = ast::ExpressionKind::Call;
    while (current_.kind != lexer::TokenKind::RightParen) {
      expression.arguments.push_back(parseExpression());
      if (!consume(lexer::TokenKind::Comma) && !consume(lexer::TokenKind::Semicolon)) {
        break;
      }
    }
    expect(lexer::TokenKind::RightParen, "`)` after call arguments");
  }
  return expression;
}

std::vector<ast::AllowsClause> Parser::parseAllowsClauses() {
  std::vector<ast::AllowsClause> clauses;
  std::vector<ast::OutlivesClause> ignoredOutlives;
  parseWhereClauses(clauses, ignoredOutlives);
  return clauses;
}

void Parser::parseWhereClauses(std::vector<ast::AllowsClause> &allows,
                               std::vector<ast::OutlivesClause> &outlives) {
  while (consume(lexer::TokenKind::KeywordWhere)) {
    while (true) {
      if (consume(lexer::TokenKind::At)) {
        const SourceLocation loc = current_.location;
        const lexer::Token longer =
            expect(lexer::TokenKind::Identifier,
                   "a lifetime identifier after `@` in a where clause");
        expectWord("outlives");
        expect(lexer::TokenKind::At,
               "`@` before the target lifetime in an outlives clause");
        const lexer::Token shorter =
            expect(lexer::TokenKind::Identifier,
                   "a target lifetime identifier after `@`");
        outlives.push_back(ast::OutlivesClause{longer.text, shorter.text, loc});
      } else {
        ast::AllowsClause clause;
        clause.location = current_.location;
        clause.context = parseTypeReference();
        expect(lexer::TokenKind::KeywordAllows, "`allows` in a where clause");
        clause.capabilities = parseEffectSet();
        allows.push_back(std::move(clause));
      }
      if (!consume(lexer::TokenKind::Comma)) {
        break;
      }
    }
  }
}

std::optional<std::string> Parser::parseOptionalLifetimeArg() {
  if (!consume(lexer::TokenKind::LeftParen)) {
    return std::nullopt;
  }
  if (!consume(lexer::TokenKind::At)) {
    fail("parse.expected_lifetime_at",
         "lifetime qualifier must begin with `@`, e.g. `own(@mem)`");
  }
  const lexer::Token life =
      expect(lexer::TokenKind::Identifier, "a lifetime name after `@`");
  expect(lexer::TokenKind::RightParen, "`)` after lifetime qualifier");
  return life.text;
}

std::vector<ast::TransitionParameter> Parser::parseLifetimeParameters() {
  std::vector<ast::TransitionParameter> lifetimes;
  if (current_.kind == lexer::TokenKind::RightParen) {
    fail("parse.empty_lifetime_parameters",
         "lifetime parameter lists cannot be empty");
  }
  while (current_.kind != lexer::TokenKind::RightParen) {
    expect(lexer::TokenKind::At, "`@` before a lifetime parameter name");
    const lexer::Token name =
        expect(lexer::TokenKind::Identifier, "a lifetime parameter name");
    expect(lexer::TokenKind::Colon, "`:` after the lifetime parameter name");
    ast::ValueType type = parseValueType();
    if (type.ownership != ast::OwnershipQualifier::None ||
        !type.reference.arguments.empty() ||
        type.reference.name.str() != "Lifetime") {
      fail("parse.expected_lifetime_constraint",
           "resource lifetime parameters must have type `Lifetime`");
    }
    lifetimes.push_back(ast::TransitionParameter{
        name.text, std::move(type), false, true, name.location});
    if (!consume(lexer::TokenKind::Comma)) {
      break;
    }
  }
  expect(lexer::TokenKind::RightParen, "`)` after lifetime parameters");
  return lifetimes;
}

ast::LiteralInitializer Parser::parseLiteralInitializer() {
  const SourceLocation location = current_.location;
  const bool isNegative = consume(lexer::TokenKind::Minus);

  if (current_.kind == lexer::TokenKind::IntegerLiteral ||
      current_.kind == lexer::TokenKind::FloatingLiteral) {
    const lexer::Token literal = current_;
    advance();
    return ast::LiteralInitializer{
        literal.kind == lexer::TokenKind::IntegerLiteral
            ? ast::LiteralKind::Integer
            : ast::LiteralKind::Floating,
        std::string(isNegative ? "-" : "") + literal.text, location};
  }

  if (current_.kind == lexer::TokenKind::BooleanLiteral) {
    if (isNegative) {
      fail("parse.invalid_signed_literal",
           "boolean literals cannot have a leading `-`");
    }
    const lexer::Token literal = current_;
    advance();
    return ast::LiteralInitializer{ast::LiteralKind::Boolean, literal.text,
                                   location};
  }

  if (current_.kind == lexer::TokenKind::Identifier &&
      current_.text == "infinity") {
    const lexer::Token literal = current_;
    advance();
    return ast::LiteralInitializer{
        ast::LiteralKind::Infinity,
        std::string(isNegative ? "-" : "") + literal.text, location};
  }

  fail("parse.expected_literal_initializer",
       "expected an integer, floating-point, boolean, or infinity literal");
}

ast::EffectOperationDeclaration Parser::parseEffectOperationDeclaration() {
  const lexer::Token opTok = expectWord("op");
  ast::EffectOperationDeclaration opDecl;
  opDecl.location = opTok.location;
  opDecl.name = expect(lexer::TokenKind::Identifier, "an effect operation name").text;
  if (consume(lexer::TokenKind::Less)) {
    if (current_.kind == lexer::TokenKind::Greater) {
      fail("parse.empty_generic_parameters", "generic parameter lists cannot be empty");
    }
    while (true) {
      if (current_.kind == lexer::TokenKind::At) {
        fail("parse.lifetime_in_angle_brackets",
             "lifetimes cannot be declared inside `<...>`; declare `(@name: Lifetime)` outside angle brackets");
      }
      const lexer::Token gName =
          expect(lexer::TokenKind::Identifier, "a generic parameter name");
      ast::TypeReference constraint;
      constraint.location = gName.location;
      if (consume(lexer::TokenKind::Colon)) {
        constraint = parseTypeReference();
        if (constraint.arguments.empty() && constraint.name.str() == "Lifetime") {
          fail("parse.lifetime_in_angle_brackets",
               "lifetimes cannot be declared inside `<...>`; declare `(@" +
                   gName.text + ": Lifetime)` outside angle brackets");
        }
      } else {
        constraint.name = {{"Type"}, gName.location};
      }
      opDecl.genericParameters.push_back(
          ast::ContextParameter{gName.text, std::move(constraint), gName.location});
      if (!consume(lexer::TokenKind::Comma)) break;
      if (current_.kind == lexer::TokenKind::Greater) {
        fail("parse.trailing_generic_parameter_comma",
             "generic parameter lists do not permit a trailing comma");
      }
    }
    expect(lexer::TokenKind::Greater, "`>` after effect operation generic parameters");
  }
  expect(lexer::TokenKind::LeftParen, "`(` after effect operation name");
  opDecl.parameters = parseTransitionParameters();
  expect(lexer::TokenKind::RightParen, "`)` after effect operation parameters");
  expect(lexer::TokenKind::Arrow, "`->` before effect operation return type");
  opDecl.resultType = parseValueType();
  expect(lexer::TokenKind::Semicolon, "`;` after effect operation declaration");
  return opDecl;
}

ast::EffectDeclaration Parser::parseEffectDeclaration() {
  const lexer::Token effTok = expectWord("effect");
  ast::EffectDeclaration decl;
  decl.location = effTok.location;
  decl.name = parseQualifiedName();
  if (consume(lexer::TokenKind::Less)) {
    if (current_.kind == lexer::TokenKind::Greater) {
      fail("parse.empty_generic_parameters", "generic parameter lists cannot be empty");
    }
    while (true) {
      if (current_.kind == lexer::TokenKind::At) {
        fail("parse.lifetime_in_angle_brackets",
             "lifetimes cannot be declared inside `<...>`; declare `(@name: Lifetime)` outside angle brackets");
      }
      const lexer::Token gName =
          expect(lexer::TokenKind::Identifier, "a generic parameter name");
      ast::TypeReference constraint;
      constraint.location = gName.location;
      if (consume(lexer::TokenKind::Colon)) {
        constraint = parseTypeReference();
        if (constraint.arguments.empty() && constraint.name.str() == "Lifetime") {
          fail("parse.lifetime_in_angle_brackets",
               "lifetimes cannot be declared inside `<...>`; declare `(@" +
                   gName.text + ": Lifetime)` outside angle brackets");
        }
      } else {
        constraint.name = {{"Type"}, gName.location};
      }
      decl.genericParameters.push_back(
          ast::ContextParameter{gName.text, std::move(constraint), gName.location});
      if (!consume(lexer::TokenKind::Comma)) break;
      if (current_.kind == lexer::TokenKind::Greater) {
        fail("parse.trailing_generic_parameter_comma",
             "generic parameter lists do not permit a trailing comma");
      }
    }
    expect(lexer::TokenKind::Greater, "`>` after effect generic parameters");
  }
  if (consume(lexer::TokenKind::LeftParen)) {
    decl.lifetimeParameters = parseLifetimeParameters();
  }
  expect(lexer::TokenKind::LeftBrace, "`{` before effect body");
  while (current_.kind != lexer::TokenKind::RightBrace) {
    if (current_.kind == lexer::TokenKind::EndOfFile) {
      fail("parse.unterminated_effect", "expected `}` before the end of effect declaration");
    }
    decl.operations.push_back(parseEffectOperationDeclaration());
  }
  advance();
  consume(lexer::TokenKind::Semicolon);
  return decl;
}

ast::HandlerDeclaration Parser::parseHandlerDeclaration() {
  const lexer::Token hTok = expectWord("handler");
  ast::HandlerDeclaration decl;
  decl.location = hTok.location;
  decl.name = parseQualifiedName();
  expect(lexer::TokenKind::LeftParen, "`(` after handler name");
  decl.parameters = parseTransitionParameters();
  expect(lexer::TokenKind::RightParen, "`)` after handler parameters");
  expectWord("handles");
  decl.handledEffect = parseTypeReference();
  if (consume(lexer::TokenKind::LeftParen)) {
    while (current_.kind != lexer::TokenKind::RightParen) {
      expect(lexer::TokenKind::At, "`@` before handled lifetime argument");
      decl.handledLifetimes.push_back(
          expect(lexer::TokenKind::Identifier, "a lifetime name after `@`").text);
      if (!consume(lexer::TokenKind::Comma)) break;
    }
    expect(lexer::TokenKind::RightParen, "`)` after handled effect lifetimes");
  }
  while (consumeWord("requires") || consume(lexer::TokenKind::KeywordWhere)) {
    while (true) {
      if (consume(lexer::TokenKind::At)) {
        const SourceLocation loc = current_.location;
        const lexer::Token ident =
            expect(lexer::TokenKind::Identifier, "an identifier after `@` in handler clause");
        if (consumeWord("outlives")) {
          expect(lexer::TokenKind::At, "`@` before target lifetime in outlives clause");
          const lexer::Token shorter =
              expect(lexer::TokenKind::Identifier, "a target lifetime identifier after `@`");
          decl.outlivesClauses.push_back(ast::OutlivesClause{ident.text, shorter.text, loc});
        } else {
          expect(lexer::TokenKind::KeywordAllows, "`allows` or `outlives` after `@" + ident.text + "`");
          ast::AllowsClause clause;
          clause.location = loc;
          clause.context.location = loc;
          clause.context.name = {{ident.text}, loc};
          clause.capabilities = parseEffectSet();
          decl.allowsClauses.push_back(std::move(clause));
        }
      } else {
        ast::AllowsClause clause;
        clause.location = current_.location;
        clause.context = parseTypeReference();
        expect(lexer::TokenKind::KeywordAllows, "`allows` in handler clause");
        clause.capabilities = parseEffectSet();
        decl.allowsClauses.push_back(std::move(clause));
      }
      if (!consume(lexer::TokenKind::Comma)) break;
    }
  }
  expect(lexer::TokenKind::LeftBrace, "`{` before handler body");
  while (current_.kind != lexer::TokenKind::RightBrace) {
    if (current_.kind == lexer::TokenKind::EndOfFile) {
      fail("parse.unterminated_handler", "expected `}` before the end of handler declaration");
    }
    if (current_.kind == lexer::TokenKind::Identifier && current_.text == "op") {
      ast::HandlerOpClause opClause;
      opClause.location = current_.location;
      advance();
      opClause.name = expect(lexer::TokenKind::Identifier, "an operation name after `op`").text;
      if (consume(lexer::TokenKind::Less)) {
        while (true) {
          if (current_.kind == lexer::TokenKind::At) {
            fail("parse.lifetime_in_angle_brackets",
                 "lifetimes cannot be declared inside `<...>`");
          }
          const lexer::Token gName =
              expect(lexer::TokenKind::Identifier, "a generic parameter name");
          ast::TypeReference constraint;
          constraint.location = gName.location;
          if (consume(lexer::TokenKind::Colon)) {
            constraint = parseTypeReference();
          } else {
            constraint.name = {{"Type"}, gName.location};
          }
          opClause.genericParameters.push_back(
              ast::ContextParameter{gName.text, std::move(constraint), gName.location});
          if (!consume(lexer::TokenKind::Comma)) break;
        }
        expect(lexer::TokenKind::Greater, "`>` after handler op generic parameters");
      }
      expect(lexer::TokenKind::LeftParen, "`(` after handler op name");
      opClause.parameters = parseTransitionParameters();
      expect(lexer::TokenKind::RightParen, "`)` after handler op parameters");
      opClause.body = parseBlock();
      decl.opClauses.push_back(std::move(opClause));
      continue;
    }
    if (current_.kind == lexer::TokenKind::KeywordReturn) {
      if (decl.returnClause) {
        fail("parse.duplicate_handler_return", "handler cannot declare more than one `return` clause");
      }
      ast::HandlerReturnClause retClause;
      retClause.location = current_.location;
      advance();
      expect(lexer::TokenKind::LeftParen, "`(` after `return` in handler finalizer");
      retClause.parameterName =
          expect(lexer::TokenKind::Identifier, "a result parameter name in handler `return(r)`").text;
      expect(lexer::TokenKind::RightParen, "`)` after handler return parameter");
      retClause.body = parseBlock();
      decl.returnClause = std::move(retClause);
      continue;
    }
    decl.setupStatements.push_back(parseStatement());
  }
  advance();
  consume(lexer::TokenKind::Semicolon);
  return decl;
}

ast::Statement Parser::parseHandleStatement(bool isReturnHandle) {
  const lexer::Token hTok = expectWord("handle");
  ast::Statement statement;
  statement.kind = ast::StatementKind::Handle;
  statement.location = hTok.location;
  statement.isReturnHandle = isReturnHandle;
  if (consumeWord("lifetime")) {
    expect(lexer::TokenKind::At, "`@name` after `handle lifetime`");
    statement.lifetimeName =
        expect(lexer::TokenKind::Identifier, "a lifetime name after `@`").text;
  }
  statement.statements.push_back(parseBlock());
  expectWord("with");
  expect(lexer::TokenKind::LeftBrace, "`{` after `with` in handle expression");
  while (current_.kind != lexer::TokenKind::RightBrace) {
    if (current_.kind == lexer::TokenKind::EndOfFile) {
      fail("parse.unterminated_handle_with", "expected `}` after `with` handler bindings");
    }
    ast::HandlerBinding binding;
    binding.location = current_.location;
    binding.effectAlias =
        expect(lexer::TokenKind::Identifier, "an effect name or alias before `=>`").text;
    expect(lexer::TokenKind::FatArrow, "`=>` between effect name and handler constructor");
    binding.handlerName = parseQualifiedName();
    if (consume(lexer::TokenKind::Less)) {
      while (true) {
        if (current_.kind == lexer::TokenKind::At) {
          fail("parse.lifetime_in_angle_brackets",
               "lifetimes cannot be passed inside `<...>`");
        }
        binding.handlerTypeArguments.push_back(parseTypeReference());
        if (!consume(lexer::TokenKind::Comma)) break;
      }
      expect(lexer::TokenKind::Greater, "`>` after handler type arguments");
    }
    expect(lexer::TokenKind::LeftParen, "`(` after handler name");
    while (current_.kind != lexer::TokenKind::RightParen) {
      binding.arguments.push_back(parseExpression());
      if (!consume(lexer::TokenKind::Comma) && !consume(lexer::TokenKind::Semicolon)) {
        break;
      }
    }
    expect(lexer::TokenKind::RightParen, "`)` after handler arguments");
    statement.handlerBindings.push_back(std::move(binding));
    if (!consume(lexer::TokenKind::Comma)) break;
  }
  expect(lexer::TokenKind::RightBrace, "`}` after `with` handler bindings");
  consume(lexer::TokenKind::Semicolon);
  return statement;
}

ast::Expression Parser::parsePerformExpression() {
  const lexer::Token pTok = expectWord("perform");
  ast::Expression expr;
  expr.kind = ast::ExpressionKind::Perform;
  expr.location = pTok.location;
  expr.name = parseQualifiedName();
  if (expr.name.components.size() < 2) {
    fail("parse.invalid_perform_target",
         "`perform` requires a qualified `Effect::operation` target");
  }
  if (consume(lexer::TokenKind::Less)) {
    while (true) {
      if (current_.kind == lexer::TokenKind::At) {
        fail("parse.lifetime_in_angle_brackets",
             "lifetimes cannot be passed inside `<...>`");
      }
      expr.typeArguments.push_back(parseTypeReference());
      if (!consume(lexer::TokenKind::Comma)) break;
    }
    expect(lexer::TokenKind::Greater, "`>` after `perform` type arguments");
  }
  expect(lexer::TokenKind::LeftParen, "`(` after `perform` operation name");
  while (current_.kind != lexer::TokenKind::RightParen) {
    expr.arguments.push_back(parseExpression());
    if (!consume(lexer::TokenKind::Comma) && !consume(lexer::TokenKind::Semicolon)) {
      break;
    }
  }
  expect(lexer::TokenKind::RightParen, "`)` after `perform` arguments");
  return expr;
}

ast::TypeAliasDeclaration Parser::parseTypeAliasDeclaration() {
  const lexer::Token typeTok = expectWord("type");
  ast::TypeAliasDeclaration decl;
  decl.location = typeTok.location;
  decl.name = parseQualifiedName();
  if (consume(lexer::TokenKind::Less)) {
    if (current_.kind == lexer::TokenKind::Greater) {
      fail("parse.empty_generic_parameters",
           "generic parameter lists cannot be empty");
    }
    while (true) {
      if (current_.kind == lexer::TokenKind::At) {
        fail("parse.lifetime_in_angle_brackets",
             "lifetimes cannot be declared inside `<...>`");
      }
      const lexer::Token paramName =
          expect(lexer::TokenKind::Identifier, "a type alias parameter name");
      ast::TypeReference constraint;
      constraint.location = paramName.location;
      if (consume(lexer::TokenKind::Colon)) {
        constraint = parseTypeReference();
      } else {
        constraint.name.location = paramName.location;
        constraint.name.components.push_back("Type");
      }
      decl.parameters.push_back(ast::ContextParameter{
          paramName.text, std::move(constraint), paramName.location});
      if (!consume(lexer::TokenKind::Comma)) break;
    }
    expect(lexer::TokenKind::Greater, "`>` after type alias parameters");
  }
  expect(lexer::TokenKind::Equal, "`=` after type alias name");
  decl.target = parseTypeReference();
  expect(lexer::TokenKind::Semicolon, "`;` after type alias declaration");
  return decl;
}

ast::ContextDeclaration Parser::parseContextDeclaration() {
  const lexer::Token contextToken =
      expect(lexer::TokenKind::KeywordContext, "`context`");
  ast::ContextDeclaration declaration;
  declaration.location = contextToken.location;
  declaration.name = parseQualifiedName();

  if (consume(lexer::TokenKind::Less)) {
    parseContextGenerics(declaration);
  }

  if (consume(lexer::TokenKind::KeywordGrants)) {
    expect(lexer::TokenKind::LeftBrace, "`{` before the grant list");
    declaration.grants = parseGrantList();
    expect(lexer::TokenKind::RightBrace, "`}` after the grant list");
  } else if (declaration.name.components.back() != "Loop") {
    fail("parse.unexpected_token", "only loop contexts can omit the grants clause");
  }
  if (current_.kind != lexer::TokenKind::Identifier) {
    fail("parse.expected_context_identifier",
         "expected a unique context identifier after the grant list");
  }
  const lexer::Token identifier = expect(
      lexer::TokenKind::Identifier,
      "a unique context identifier after the grant list");
  declaration.identifier = identifier.text;
  declaration.identifierLocation = identifier.location;
  expect(lexer::TokenKind::Semicolon, "`;` after the context declaration");
  return declaration;
}

ast::ResourceDeclaration Parser::parseResourceDeclaration() {
  const lexer::Token resourceToken =
      expect(lexer::TokenKind::KeywordResource, "`resource`");
  ast::ResourceDeclaration declaration;
  declaration.location = resourceToken.location;
  declaration.name = parseQualifiedName();

  if (consume(lexer::TokenKind::Less)) {
    declaration.parameters = parseGenericParameters();
  }
  if (consume(lexer::TokenKind::LeftParen)) {
    declaration.lifetimeParameters = parseLifetimeParameters();
  }

  expect(lexer::TokenKind::LeftBrace, "`{` before the resource body");
  while (current_.kind != lexer::TokenKind::RightBrace) {
    if (current_.kind == lexer::TokenKind::EndOfFile) {
      fail("parse.unterminated_resource",
           "expected `}` before the end of the resource declaration");
    }
    if (current_.kind == lexer::TokenKind::Identifier &&
        current_.text == "policy") {
      advance();
      const lexer::Token pol =
          expect(lexer::TokenKind::Identifier, "a resource SoA policy name");
      declaration.soaPolicy = pol.text;
      expect(lexer::TokenKind::Semicolon, "`;` after resource policy");
      continue;
    }
    if (current_.kind == lexer::TokenKind::Identifier &&
        (current_.text == "droppable" || current_.text == "must_complete" ||
         current_.text == "terminal")) {
      const std::string life = current_.text;
      advance();
      ast::ResourceStateDeclaration st = parseResourceStateDeclaration();
      st.lifecycle = life;
      declaration.states.push_back(std::move(st));
      continue;
    }
    if (current_.kind == lexer::TokenKind::KeywordState) {
      declaration.states.push_back(parseResourceStateDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::KeywordAccumulator) {
      declaration.accumulators.push_back(
          parseResourceAccumulatorDeclaration());
      continue;
    }
    if (current_.kind == lexer::TokenKind::KeywordTransition ||
        current_.kind == lexer::TokenKind::KeywordAwait) {
      declaration.transitions.push_back(parseResourceTransitionDeclaration());
      continue;
    }
    fail("parse.expected_resource_member",
         "expected a policy, state, accumulator, or transition declaration, found " +
             std::string(lexer::tokenKindName(current_.kind)));
  }
  expect(lexer::TokenKind::RightBrace, "`}` after the resource body");
  consume(lexer::TokenKind::Semicolon);
  return declaration;
}

ast::ResourcePoolDeclaration Parser::parseResourcePoolDeclaration() {
  const lexer::Token poolToken = expectWord("pool");
  const lexer::Token name =
      expect(lexer::TokenKind::Identifier, "a resource pool name");
  expect(lexer::TokenKind::Colon, "`:` after resource pool name");
  ast::ResourcePoolDeclaration decl;
  decl.location = poolToken.location;
  decl.name = name.text;
  decl.resourceType = parseTypeReference();
  expect(lexer::TokenKind::LeftBrace, "`{` before resource pool properties");
  while (current_.kind != lexer::TokenKind::RightBrace) {
    if (current_.kind == lexer::TokenKind::EndOfFile) {
      fail("parse.unterminated_pool",
           "expected `}` before the end of the resource pool declaration");
    }
    const lexer::Token prop =
        expect(lexer::TokenKind::Identifier, "a resource pool property name");
    if (prop.text == "tile_shape") {
      expect(lexer::TokenKind::LeftBracket, "`[` before `tile_shape` dimensions");
      while (current_.kind != lexer::TokenKind::RightBracket) {
        const lexer::Token dim = expect(lexer::TokenKind::IntegerLiteral,
                                        "an integer dimension in `tile_shape`");
        decl.tileShape.push_back(std::stoll(dim.text));
        if (!consume(lexer::TokenKind::Comma)) break;
      }
      expect(lexer::TokenKind::RightBracket, "`]` after `tile_shape` dimensions");
      expect(lexer::TokenKind::Semicolon, "`;` after resource pool property");
      continue;
    }
    const lexer::Token val =
        expect(lexer::TokenKind::IntegerLiteral, "an integer value for `" + prop.text + "`");
    const std::int64_t parsed = std::stoll(val.text);
    if (prop.text == "capacity") {
      decl.capacity = parsed;
    } else if (prop.text == "tile_extent") {
      decl.tileExtent = parsed;
    } else {
      fail("parse.unknown_pool_property",
           "unknown resource pool property `" + prop.text +
               "` (expected `capacity`, `tile_extent`, or `tile_shape`)");
    }
    expect(lexer::TokenKind::Semicolon, "`;` after resource pool property");
  }
  expect(lexer::TokenKind::RightBrace, "`}` after resource pool properties");
  consume(lexer::TokenKind::Semicolon);
  return decl;
}

ast::ResourceAccumulatorDeclaration
Parser::parseResourceAccumulatorDeclaration() {
  const lexer::Token accumulatorToken =
      expect(lexer::TokenKind::KeywordAccumulator, "`accumulator`");
  const lexer::Token state =
      expect(lexer::TokenKind::Identifier, "a previously declared state name");
  expect(lexer::TokenKind::LeftParen,
         "`(` after the accumulator state name");
  ast::QualifiedName scope = parseQualifiedName();
  std::string op;
  if (consume(lexer::TokenKind::Comma)) {
    const lexer::Token opTok = expect(
        lexer::TokenKind::Identifier,
        "an accumulator reduction operator (`add`, `mul`, `min`, or `max`)");
    op = opTok.text;
  }
  expect(lexer::TokenKind::RightParen, "`)` after the accumulator scope");
  expect(lexer::TokenKind::Semicolon, "`;` after the accumulator declaration");
  return ast::ResourceAccumulatorDeclaration{
      state.text, std::move(scope), std::move(op), state.location,
      accumulatorToken.location};
}

ast::ResourceStateDeclaration Parser::parseResourceStateDeclaration() {
  const lexer::Token stateToken =
      expect(lexer::TokenKind::KeywordState, "`state`");
  const lexer::Token name =
      expect(lexer::TokenKind::Identifier, "a resource state name");

  ast::ResourceStateDeclaration declaration;
  declaration.name = name.text;
  declaration.location = stateToken.location;
  expect(lexer::TokenKind::LeftParen, "`(` after the resource state name");
  declaration.fields = parseResourceFields();
  expect(lexer::TokenKind::RightParen, "`)` after the resource state fields");
  expect(lexer::TokenKind::Semicolon, "`;` after the resource state");
  return declaration;
}

ast::ResourceTransitionDeclaration
Parser::parseResourceTransitionDeclaration() {
  const SourceLocation declarationLocation = current_.location;
  const bool isAwait = consume(lexer::TokenKind::KeywordAwait);
  expect(lexer::TokenKind::KeywordTransition,
         isAwait ? "`transition` after `await`" : "`transition`");
  const lexer::Token name =
      expect(lexer::TokenKind::Identifier, "a transition name");

  ast::ResourceTransitionDeclaration declaration;
  declaration.name = name.text;
  declaration.isAwait = isAwait;
  declaration.location = declarationLocation;
  if (consume(lexer::TokenKind::Less)) {
    declaration.genericParameters = parseGenericParameters();
  }

  expect(lexer::TokenKind::LeftParen, "`(` after the transition name");
  declaration.parameters = parseTransitionParameters();
  expect(lexer::TokenKind::RightParen, "`)` after transition parameters");
  expect(lexer::TokenKind::Arrow, "`->` before the target state");
  declaration.resultState = parseTypeReference();

  if (consume(lexer::TokenKind::Bang)) {
    declaration.effects = parseEffectSet();
  }

  parseWhereClauses(declaration.allowsClauses, declaration.outlivesClauses);

  if (current_.kind == lexer::TokenKind::Identifier &&
      current_.text == "impl") {
    advance();
    const lexer::Token implTok = expect(
        lexer::TokenKind::Identifier,
        "a transition implementation kind (`async_copy_issue`, "
        "`async_copy_wait`, `repack`, or `accumulator_commit`)");
    declaration.implKind = implTok.text;
  }

  expect(lexer::TokenKind::Semicolon, "`;` after the transition");
  return declaration;
}

ast::QualifiedName Parser::parseQualifiedName() {
  const lexer::Token first =
      expect(lexer::TokenKind::Identifier, "an identifier");
  ast::QualifiedName name;
  name.location = first.location;
  name.components.push_back(first.text);

  while (consume(lexer::TokenKind::ColonColon)) {
    name.components.push_back(
        expect(lexer::TokenKind::Identifier, "an identifier after `::`").text);
  }
  return name;
}

ast::TypeReference Parser::parseTypeReference() {
  if (current_.kind == lexer::TokenKind::IntegerLiteral) {
    const lexer::Token num = current_;
    advance();
    ast::TypeReference literalRef;
    literalRef.location = num.location;
    literalRef.name.location = num.location;
    literalRef.name.components.push_back(num.text);
    return literalRef;
  }
  return parseTypeReference(parseQualifiedName());
}

ast::TypeReference Parser::parseTypeReference(ast::QualifiedName name) {
  ast::TypeReference reference;
  reference.name = std::move(name);
  reference.location = reference.name.location;

  if (!consume(lexer::TokenKind::Less)) {
    return reference;
  }

  if (current_.kind == lexer::TokenKind::Greater) {
    fail("parse.empty_type_arguments", "type argument lists cannot be empty");
  }

  while (true) {
    if (current_.kind == lexer::TokenKind::At) {
      fail("parse.lifetime_in_angle_brackets",
           "lifetimes cannot be placed inside `<...>`; declare `@name: "
           "Lifetime` and attach via `own(@name)`, `view(@name)`, or "
           "`mut_view(@name)`");
    }
    reference.arguments.push_back(parseTypeReference());
    if (!consume(lexer::TokenKind::Comma)) {
      break;
    }
    if (current_.kind == lexer::TokenKind::Greater) {
      fail("parse.trailing_type_argument_comma",
           "type argument lists do not permit a trailing comma");
    }
  }
  expect(lexer::TokenKind::Greater, "`>` after type arguments");
  return reference;
}

ast::ValueType Parser::parseValueType() {
  ast::ValueType type;
  type.location = current_.location;
  if (consume(lexer::TokenKind::KeywordOwn)) {
    type.ownership = ast::OwnershipQualifier::Own;
    type.lifetime = parseOptionalLifetimeArg();
    type.reference = parseTypeReference();
    return type;
  }
  if (current_.kind == lexer::TokenKind::Identifier &&
      (current_.text == "view" || current_.text == "mut_view")) {
    ast::QualifiedName name = parseQualifiedName();
    if (name.components.size() == 1 &&
        current_.kind == lexer::TokenKind::LeftParen) {
      type.ownership = name.components.front() == "view"
                           ? ast::OwnershipQualifier::View
                           : ast::OwnershipQualifier::MutView;
      type.lifetime = parseOptionalLifetimeArg();
      type.reference = parseTypeReference();
      return type;
    }
    type.reference = parseTypeReference(std::move(name));
    return type;
  }
  type.reference = parseTypeReference();
  return type;
}

void Parser::parseContextGenerics(ast::ContextDeclaration &declaration) {
  if (current_.kind == lexer::TokenKind::Greater) {
    fail("parse.empty_context_generics",
         "context generic lists cannot be empty");
  }

  ast::QualifiedName firstName = parseQualifiedName();
  if (consume(lexer::TokenKind::Colon)) {
    if (firstName.components.size() != 1) {
      fail("parse.qualified_generic_parameter",
           "generic parameter names cannot be qualified");
    }
    declaration.parameters.push_back(ast::ContextParameter{
        firstName.components.front(), parseTypeReference(),
        firstName.location});

    while (consume(lexer::TokenKind::Comma)) {
      if (current_.kind == lexer::TokenKind::Greater) {
        fail("parse.trailing_generic_parameter_comma",
             "generic parameter lists do not permit a trailing comma");
      }
      const lexer::Token name =
          expect(lexer::TokenKind::Identifier, "a generic parameter name");
      expect(lexer::TokenKind::Colon,
             "`:` after the generic parameter name; context declarations "
             "cannot mix generic parameters and concrete arguments");
      declaration.parameters.push_back(ast::ContextParameter{
          name.text, parseTypeReference(), name.location});
    }
    expect(lexer::TokenKind::Greater, "`>` after context parameters");
    return;
  }

  declaration.arguments.push_back(
      parseTypeReference(std::move(firstName)));
  while (consume(lexer::TokenKind::Comma)) {
    if (current_.kind == lexer::TokenKind::Greater) {
      fail("parse.trailing_type_argument_comma",
           "type argument lists do not permit a trailing comma");
    }
    declaration.arguments.push_back(parseTypeReference());
  }
  expect(lexer::TokenKind::Greater,
         "`>` after context arguments; context declarations cannot mix "
         "concrete arguments and generic parameters");
}

std::vector<ast::ContextParameter> Parser::parseGenericParameters() {
  std::vector<ast::ContextParameter> parameters;
  if (current_.kind == lexer::TokenKind::Greater) {
    fail("parse.empty_generic_parameters",
         "generic parameter lists cannot be empty");
  }

  while (true) {
    if (current_.kind == lexer::TokenKind::At) {
      fail("parse.lifetime_in_angle_brackets",
           "lifetimes cannot be declared inside `<...>`; declare `(@name: "
           "Lifetime)` outside angle brackets");
    }
    const lexer::Token name =
        expect(lexer::TokenKind::Identifier, "a generic parameter name");
    expect(lexer::TokenKind::Colon, "`:` after the generic parameter name");
    ast::TypeReference constraint = parseTypeReference();
    if (constraint.arguments.empty() && constraint.name.str() == "Lifetime") {
      fail("parse.lifetime_in_angle_brackets",
           "lifetimes cannot be declared inside `<...>`; declare `(@" +
               name.text + ": Lifetime)` outside angle brackets");
    }
    parameters.push_back(
        ast::ContextParameter{name.text, std::move(constraint), name.location});

    if (!consume(lexer::TokenKind::Comma)) {
      break;
    }
    if (current_.kind == lexer::TokenKind::Greater) {
      fail("parse.trailing_generic_parameter_comma",
           "generic parameter lists do not permit a trailing comma");
    }
  }

  expect(lexer::TokenKind::Greater, "`>` after context parameters");
  return parameters;
}

std::vector<ast::GrantDeclaration> Parser::parseGrantList() {
  std::vector<ast::GrantDeclaration> grants;
  while (current_.kind != lexer::TokenKind::RightBrace) {
    if (current_.kind == lexer::TokenKind::EndOfFile) {
      fail("parse.unterminated_grant_list",
           "expected `}` before the end of file");
    }

    ast::TypeReference capability = parseTypeReference();
    const SourceLocation location = capability.location;
    grants.push_back(
        ast::GrantDeclaration{std::move(capability), location});

    if (!consume(lexer::TokenKind::Comma)) {
      break;
    }
  }
  return grants;
}

std::vector<ast::ResourceField> Parser::parseResourceFields() {
  std::vector<ast::ResourceField> fields;
  while (current_.kind != lexer::TokenKind::RightParen) {
    const lexer::Token name =
        expect(lexer::TokenKind::Identifier, "a resource field name");
    expect(lexer::TokenKind::Colon, "`:` after the resource field name");
    fields.push_back(
        ast::ResourceField{name.text, parseValueType(), name.location});

    if (!consume(lexer::TokenKind::Comma)) {
      break;
    }
  }
  return fields;
}

std::vector<ast::TransitionParameter> Parser::parseTransitionParameters() {
  std::vector<ast::TransitionParameter> parameters;
  while (current_.kind != lexer::TokenKind::RightParen) {
    const bool isAtEvidence = consume(lexer::TokenKind::At);
    const lexer::Token name =
        expect(lexer::TokenKind::Identifier, "a transition parameter name");
    expect(lexer::TokenKind::Colon,
           "`:` after the transition parameter name");
    ast::ValueType paramType = parseValueType();
    const bool isLifetime =
        isAtEvidence &&
        paramType.ownership == ast::OwnershipQualifier::None &&
        paramType.reference.arguments.empty() &&
        paramType.reference.name.str() == "Lifetime";
    parameters.push_back(ast::TransitionParameter{
        name.text, std::move(paramType), isAtEvidence && !isLifetime,
        isLifetime, name.location});

    if (!consume(lexer::TokenKind::Comma) &&
        !consume(lexer::TokenKind::Semicolon)) {
      break;
    }
  }
  return parameters;
}

std::vector<ast::TypeReference> Parser::parseEffectSet() {
  expect(lexer::TokenKind::LeftBrace, "`{` before the capability set");
  std::vector<ast::TypeReference> capabilities;
  while (current_.kind != lexer::TokenKind::RightBrace) {
    capabilities.push_back(parseTypeReference());
    if (!consume(lexer::TokenKind::Comma)) {
      break;
    }
  }
  expect(lexer::TokenKind::RightBrace, "`}` after the capability set");
  return capabilities;
}

bool Parser::consume(lexer::TokenKind kind) {
  if (current_.kind != kind) {
    return false;
  }
  advance();
  return true;
}

lexer::Token Parser::expect(lexer::TokenKind kind,
                            const std::string &expectation) {
  if (current_.kind != kind) {
    fail("parse.unexpected_token",
         "expected " + expectation + ", found " +
             std::string(lexer::tokenKindName(current_.kind)));
  }
  lexer::Token token = current_;
  advance();
  return token;
}

[[noreturn]] void Parser::fail(const std::string &code,
                               const std::string &message) const {
  throw DiagnosticError({code, message, current_.location});
}

void Parser::advance() { current_ = lexer_.next(); }

} // namespace metreon::parser
