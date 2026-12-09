NEWSBLUR.ReaderNewsletters = function (options) {
    var defaults = {
        'width': 800
    };

    this.options = $.extend({}, defaults, options);
    this.model = NEWSBLUR.assets;
    this.runner();
};

NEWSBLUR.ReaderNewsletters.prototype = new NEWSBLUR.Modal;
NEWSBLUR.ReaderNewsletters.prototype.constructor = NEWSBLUR.ReaderNewsletters;

_.extend(NEWSBLUR.ReaderNewsletters.prototype, {

    runner: function () {
        this.make_modal();
        this.open_modal(_.bind(function () {
            $('.NB-newsletters-email').click();
        }, this));

        this.$modal.bind('click', $.rescope(this.handle_click, this));
    },

    make_modal: function () {
        var self = this;
        var domain = NEWSBLUR.Globals.newsletter_email_domain || 'newsletters.newsblur.com';
        var imap_address = NEWSBLUR.Globals.newsletter_imap_address || '';
        var email = imap_address || (NEWSBLUR.Globals.username + "-" + NEWSBLUR.Globals.secret_token + "@" + domain);

        var setup_instructions = [];
        if (imap_address) {
            // reader_newsletters.js: with an IMAP mailbox configured the address is a real
            // inbox NewsBlur polls, so the Gmail forwarding steps don't apply.
            setup_instructions.push($.make('p', gettext('Newsletters sent to this address are added to NewsBlur automatically. Subscribe to newsletters with this address, or forward them to it.')));
        } else {
            setup_instructions.push($.make('p', gettext('To read your email newsletters in NewsBlur, forward your newsletters to your custom email address shown above.')));
            // reader_newsletters.js: The bold Gmail menu labels translate separately, as Gmail shows them in its own language.
            setup_instructions.push($.make('p', interpolate(gettext("In Gmail, go to %(settings_menu)s and click on %(add_button)s. Add your custom NewsBlur email address."), {
                settings_menu: '<b>' + gettext('Settings &gt; Forwarding') + '</b>',
                add_button: '<b>' + _.escape(gettext('Add a forwarding address')) + '</b>'
            }, true)));
            setup_instructions.push($.make('p', gettext('Gmail will walk you through confirming the email address. You\'ll want to come back to NewsBlur and look for the confirmation email under the "Newsletters" folder.')));
            setup_instructions.push($.make('p', gettext('Next, create a filter with all of your newsletters so that they forward to the custom address on NewsBlur.')));
            setup_instructions.push($.make('img', { src: NEWSBLUR.Globals.MEDIA_URL + "/img/reader/newsletters_gmail.png", className: 'NB-newsletters-gmail' }));
        }

        this.$modal = $.make('div', { className: 'NB-modal-newsletters NB-modal' }, [
            $.make('h2', { className: 'NB-modal-title' }, [
                $.make('div', { className: 'NB-icon' }),
                gettext('Email Newsletters'),
                $.make('div', { className: 'NB-icon-dropdown' })
            ]),

            $.make('fieldset', [
                $.make('legend', gettext('Forwarding email address'))
            ]),
            $.make('div', { className: 'NB-newsletters-group' }, [
                $.make('input', { type: 'text', value: email, className: 'NB-newsletters-email' })
            ]),

            $.make('fieldset', [
                $.make('legend', gettext('Setup instructions'))
            ]),
            $.make('div', { className: 'NB-newsletters-group' }, setup_instructions)
        ]);
    },

    // ===========
    // = Actions =
    // ===========

    handle_click: function (elem, e) {
        var self = this;

        $.targetIs(e, { tagSelector: '.NB-newsletters-email' }, function ($t, $p) {
            e.preventDefault();
            $t.select();
        });
    }

});
